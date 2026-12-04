"""Task 1 - calibration + GIL (ThreadPoolExecutor) vs process isolation (ProcessPoolExecutor).

Work item i (pure Python, deterministic, seeded by sha256(f"{nodename}:{login}")):
  1. proof-of-work: smallest 32-bit nonce with sha256(seed || i || nonce)[0] == 0
  2. modular arithmetic: deterministic Miller-Rabin (12 prime bases, pow(a, d, n)) over the
     32 odd numbers after a 64-bit start derived from that digest -> prime count, max prime gap.
Each item yields four uint32 values; the output digest is SHA-256 over all items in index
order, so it is identical for every p and both executors.

Calibration finds N with T1(N) in [720 s, 900 s] (serial, in-process). The p-sweeps use the
handout's scaled sub-workload N/4 with its own serial T1: this M4 has only 4 performance
cores (4P + 6E), and nine GIL-bound thread runs at full N would alone exceed two hours.
"""
import hashlib
import multiprocessing as mp
import os
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import kf_common as kc

LOG = "logs/task1.jsonl"
TRIALS = 3
TARGET_S = 810.0
WINDOW_S = (720.0, 900.0)
SUB_DIVISOR = 4
MAX_RECALIBRATIONS = 3
PROBE_FIRST_N = 400
PROBE_SECONDS = 10.0
BASE = 10 ** 15
SPAN = 10 ** 12
WINDOW_ODDS = 32
MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)   # deterministic for n < 3.3e24
NO_PRIME = 0xFFFFFFFF


def is_prime(n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def work_item(seed, i):
    prefix = seed + i.to_bytes(8, "little")
    nonce = 0
    while True:
        digest = hashlib.sha256(prefix + nonce.to_bytes(4, "little")).digest()
        if digest[0] == 0:
            break
        nonce += 1
    start = (BASE + int.from_bytes(digest[1:9], "little") % SPAN) | 1
    primes = [k for k in range(start, start + 2 * WINDOW_ODDS, 2) if is_prime(k)]
    gap = max((b - a for a, b in zip(primes, primes[1:])), default=0)
    first = primes[0] - start if primes else NO_PRIME
    return nonce, len(primes), gap, first


def run_chunk(lo, hi):
    start = kc.worker_start()
    seed = bytes.fromhex(kc.machine_seed_hex())
    out = array("I")
    for i in range(lo, hi):
        out.extend(work_item(seed, i))
    return kc.worker_stamp(start, {"lo": lo, "hi": hi, "items": out})


def chunks(n, p):
    return [(k * n // p, (k + 1) * n // p) for k in range(p)]


def reduce_results(results):
    results = sorted(results, key=lambda r: r["lo"])
    items = [r.pop("items") for r in results]
    counts = [a[1::4] for a in items]
    gaps = [a[2::4] for a in items]
    return (kc.sha256_parts(a.tobytes() for a in items),
            {"items": sum(len(a) // 4 for a in items), "primes_found": sum(sum(c) for c in counts),
             "max_prime_gap": max(max(g) for g in gaps if len(g)), "pow_nonce_sum": sum(sum(a[0::4]) for a in items)},
            results)


def run_serial(n):
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    t1 = kc.now_ns()
    results = [run_chunk(0, n)]
    t2 = kc.now_ns()
    digest, result, workers = reduce_results(results)
    t3 = kc.now_ns()
    return _measured(1, [os.getpid()], (t0, t1, t2, t3), s0, workers, digest, result)


def run_threads(n, p):
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    pool = ThreadPoolExecutor(max_workers=p)
    t1 = kc.now_ns()
    futures = [pool.submit(run_chunk, lo, hi) for lo, hi in chunks(n, p)]
    results = [f.result() for f in futures]
    t2 = kc.now_ns()
    pool.shutdown(wait=True)
    digest, result, workers = reduce_results(results)
    t3 = kc.now_ns()
    rec = _measured(p, [os.getpid()] * p, (t0, t1, t2, t3), s0, workers, digest, result)
    rec["worker_thread_ids"] = sorted(w["thread_native_id"] for w in workers)
    return rec


def run_processes(n, p):
    ctx = mp.get_context("spawn")
    barrier, pid_queue = ctx.Barrier(p + 1), ctx.Queue()
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    pool = ProcessPoolExecutor(max_workers=p, mp_context=ctx,
                               initializer=kc.pool_worker_init, initargs=(barrier, pid_queue))
    try:
        futures = [pool.submit(run_chunk, lo, hi) for lo, hi in chunks(n, p)]
        barrier.wait(kc.BARRIER_TIMEOUT_S)
        pids = sorted(pid_queue.get(timeout=kc.BARRIER_TIMEOUT_S) for _ in range(p))
        t1 = kc.now_ns()
        results = [f.result() for f in futures]
        t2 = kc.now_ns()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    digest, result, workers = reduce_results(results)
    t3 = kc.now_ns()
    return _measured(p, pids, (t0, t1, t2, t3), s0, workers, digest, result)


def _measured(p, pids, stamps, s0, workers, digest, result):
    return {"parent_pid": os.getpid(), "worker_pids": pids, **kc.phases(*stamps),
            "parent_delta": kc.snapshot_delta(s0, kc.snapshot()), "workers": workers,
            "digest_sha256": digest, "result": result}


def calibrate(log, target_s):
    probes, n = [], PROBE_FIRST_N
    for _ in range(2):
        rec = run_serial(n)
        probes.append({"n": n, "T_p_s": rec["T_p_s"], "s_per_item": rec["T_p_s"] / n})
        n = int(min(PROBE_SECONDS, target_s / 40) / probes[-1]["s_per_item"])
    window = tuple(w * target_s / TARGET_S for w in WINDOW_S)
    n_full = int(target_s / probes[-1]["s_per_item"])
    for attempt in range(1, MAX_RECALIBRATIONS + 1):
        rec = run_serial(n_full)
        base = {"variant": "serial_full_N", "workload": "N", "W": n_full, "p": 1, "trial": attempt,
                "calibration": True}
        kc.finish_trial(log, base, rec, rec["T_p_s"])
        if window[0] <= rec["T_p_s"] <= window[1]:
            break
        n_full = int(n_full * target_s / rec["T_p_s"])
    else:
        raise SystemExit(f"calibration did not land T1 in {window}")
    log.write({"type": "calibration", "W_name": "N", "N": n_full, "T1_full_s": rec["T_p_s"],
               "window_s": list(window), "probes": probes, "sub_divisor": SUB_DIVISOR,
               "perf_cores": kc.perf_core_count()})
    return n_full


def main():
    args = kc.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = kc.parse_ps(args.ps)
    log = kc.start_log(args.log, "task1", {"trials": args.trials, "ps": ps, "target_s": args.target_s,
                                           "window_s": WINDOW_S, "sub_divisor": SUB_DIVISOR})
    n_full = args.w or calibrate(log, args.target_s)
    n = n_full // SUB_DIVISOR
    print(f"[task1] N = {n_full} items (T1 window), sweeps use N/{SUB_DIVISOR} = {n}", flush=True)
    records = []
    for rep in range(1, args.trials + 1):
        serial = run_serial(n)
        t1 = serial["T_p_s"]
        common = {"workload": f"N/{SUB_DIVISOR}", "W": n, "trial": rep}
        records.append(kc.finish_trial(log, {"variant": "serial", "p": 1, **common}, serial, t1))
        for variant, runner in (("threads", run_threads), ("processes", run_processes)):
            for p in ps:
                records.append(kc.finish_trial(log, {"variant": variant, "p": p, **common}, runner(n, p), t1))
    kc.print_summary(records)


if __name__ == "__main__":
    main()
