"""Task 3 - Task 2 re-architected on zero-copy SharedMemory + Barrier(p) double buffering.

Two pre-allocated SharedMemory buffers A and B hold the grid. In step s every worker reads
its slice (+ ghost cells) from buffer s%2, writes the relaxed slice into buffer (s+1)%2,
then waits on multiprocessing.Barrier(p); the roles swap each step. No grid bytes are
pickled. The kernel and partition are imported from Task 2, so after 500 steps the final
SHA-256 must equal Task 2's bit for bit. Per worker we log compute time and barrier wait
(synchronization penalty) and the number of slice boundaries that split a cache line
(the only places two workers write the same line -> false-sharing exposure).
"""
import json
import multiprocessing as mp
import os
import statistics
from multiprocessing import shared_memory

import kf_common as kc
from task2_ipc import STEPS, initial_grid, interior_slices, relax_segment

LOG = "logs/task3.jsonl"
TASK2_LOG = "logs/task2.jsonl"
TRIALS = 3


def _attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:                                  # Python < 3.13 has no track=
        return shared_memory.SharedMemory(name=name)


def shm_worker(wid, names, lo, hi, steps, barrier, ready_q, start_evt, result_q):
    start = kc.worker_start()
    shms = [_attach(n) for n in names]
    bufs = (shms[0].buf, shms[1].buf)
    compute = wait = 0
    try:
        ready_q.put(os.getpid())
        start_evt.wait(kc.WAIT_TIMEOUT_S)
        for s in range(steps):
            src, dst = bufs[s & 1], bufs[(s + 1) & 1]
            t = kc.now_ns()
            dst[lo:hi] = relax_segment(bytes(src[lo - 1:hi + 1]))
            compute += kc.now_ns() - t
            t = kc.now_ns()
            barrier.wait(kc.WAIT_TIMEOUT_S)
            wait += kc.now_ns() - t
    finally:
        del bufs
        for s in shms:
            s.close()
    result_q.put(kc.worker_stamp(start, {"worker_id": wid, "lo": lo, "hi": hi,
                                         "compute_s": kc.ns_to_s(compute), "barrier_wait_s": kc.ns_to_s(wait)}))


def run_shm(cells, p, steps=STEPS):
    ctx = mp.get_context("spawn")
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    grid = initial_grid(cells)
    shms = []
    for _ in range(2):
        s = shared_memory.SharedMemory(create=True, size=cells)
        s.buf[:cells] = grid
        shms.append(s)
    bounds = interior_slices(cells, p)
    barrier, ready_q, result_q, start_evt = ctx.Barrier(p), ctx.Queue(), ctx.Queue(), ctx.Event()
    names = [s.name for s in shms]
    procs = [ctx.Process(target=shm_worker, args=(wid, names, lo, hi, steps, barrier, ready_q, start_evt, result_q))
             for wid, (lo, hi) in enumerate(bounds)]
    try:
        for proc in procs:
            proc.start()
        pids = sorted(ready_q.get(timeout=kc.BARRIER_TIMEOUT_S) for _ in procs)
        t1 = kc.now_ns()
        start_evt.set()
        workers = sorted((result_q.get(timeout=kc.WAIT_TIMEOUT_S) for _ in procs), key=lambda w: w["worker_id"])
        t2 = kc.now_ns()
        for proc in procs:
            proc.join()
        final = bytes(shms[steps & 1].buf[:cells])
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for s in shms:
            s.close()
            s.unlink()
    digest = kc.sha256_parts([final])
    t3 = kc.now_ns()
    line = int(kc.host_info()["cacheline_bytes"] or 64)
    return {"parent_pid": os.getpid(), "worker_pids": pids, **kc.phases(t0, t1, t2, t3),
            "parent_delta": kc.snapshot_delta(s0, kc.snapshot()), "workers": workers,
            "digest_sha256": digest,
            "T_barrier_wait_mean_s": statistics.mean(w["barrier_wait_s"] for w in workers),
            "T_barrier_wait_max_s": max(w["barrier_wait_s"] for w in workers),
            "boundary_lines_shared": sum(1 for lo, _ in bounds[1:] if lo % line),
            "result": {"cells": cells, "steps": steps, "grid_sum": sum(final)}}


def task2_reference(path):
    """L and per-p digest / e(p) of Task 2, so Task 3 reuses the identical workload."""
    cells, digests, rows = None, {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("type") == "calibration":
                cells = r["L"]
            elif r.get("type") == "trial":
                digests.setdefault(r["p"], set()).add(r["digest_sha256"])
                rows.setdefault(r["p"], []).append(r)
    return cells, digests, rows


def compare_with_task2(records, rows2):
    print("  e(p) Task 2 (Pool.map IPC) vs Task 3 (SharedMemory + Barrier):")
    for p in sorted({r["p"] for r in records}):
        tp3 = statistics.mean(r["T_p_s"] for r in records if r["p"] == p)
        t13 = statistics.mean(r["T1_s"] for r in records if r["p"] == p)
        kf3 = kc.karp_flatt(p, t13, tp3)
        kf2 = None
        if rows2.get(p):
            kf2 = kc.karp_flatt(p, statistics.mean(r["T1_s"] for r in rows2[p]), statistics.mean(r["T_p_s"] for r in rows2[p]))
        fmt = lambda kf: "   -   " if kf is None or kf["e_karp_flatt"] is None else f"{kf['e_karp_flatt']:+.4f}"
        s2 = "-" if kf2 is None else f"{kf2['S_p']:.3f}"
        print(f"    p={p}: S2={s2} S3={kf3['S_p']:.3f} | e2={fmt(kf2)} e3={fmt(kf3)}")


def main():
    parser = kc.base_parser(__doc__.splitlines()[0], LOG, TRIALS, 0.0)
    parser.add_argument("--task2-log", default=TASK2_LOG)
    args = parser.parse_args()
    ps = kc.parse_ps(args.ps)
    cells2, digests2, rows2 = task2_reference(args.task2_log) if os.path.exists(args.task2_log) else (None, {}, {})
    cells = args.w or cells2
    if not cells:
        raise SystemExit("run task2_ipc.py first (Task 3 reuses its calibrated L) or pass --w")
    log = kc.start_log(args.log, "task3", {"trials": args.trials, "ps": (1, *ps), "steps": STEPS,
                                           "L_from_task2": cells2, "L": cells})
    print(f"[task3] L = {cells} cells (from Task 2), {STEPS} steps", flush=True)
    records = []
    for rep in range(1, args.trials + 1):
        t1 = None
        for p in (1, *ps):
            rec = run_shm(cells, p)
            t1 = rec["T_p_s"] if p == 1 else t1
            rec["task2_digest_match"] = rec["digest_sha256"] in digests2.get(p, set()) if digests2 else None
            base = {"variant": "shm_barrier", "workload": "L", "W": cells, "p": p, "trial": rep}
            records.append(kc.finish_trial(log, base, rec, t1))
    kc.print_summary(records)
    compare_with_task2(records, rows2)


if __name__ == "__main__":
    main()
