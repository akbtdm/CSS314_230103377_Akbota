"""Task 2 - memory bandwidth & cache contention under weak scaling.

Each worker owns a private array('Q') of M1 64-bit words (well above the per-core
L2 of the machine), seeded from the machine identity. It performs 40 sweeps; each
sweep is PASSES read-modify-write passes with a pseudo-random prime stride
(>= 17 words = 136 B, so every touched word sits on its own cache line) visited
in a shuffled offset order. The transform is a seeded byte permutation applied
through C-level strided slices (gather -> bytes.translate -> scatter), so the
interpreter is not the bottleneck: the memory system is. After every sweep a
sparse 1/64 sample of the buffer is folded into a running SHA-256.
"""
import hashlib
import random
from array import array

import telemetry_lib as tl

LOG = "logs/task2.jsonl"
TRIALS = 2
TARGET_S = 150.0
SWEEPS = 40
PASSES = 12
STRIDES = (17, 19, 23, 29, 31, 37, 41, 43)
SPARSE_STEP = 64
INIT_CHUNK_WORDS = 1 << 20
WORD_BYTES = 8
M_ALIGN = 4096
MEMORY_BUDGET_FRACTION = 0.35
PROBES = ((2 * 1024 * 1024, 1), (8 * 1024 * 1024, 2))


def _allocate(rng, m):
    buf = array("Q")
    left = m
    while left:
        k = min(left, INIT_CHUNK_WORDS)
        buf.frombytes(rng.randbytes(WORD_BYTES * k))
        left -= k
    return buf


def membw_worker(worker_id, m, sweeps=SWEEPS):
    t_start = tl.now_ns()
    seed_hex = tl.worker_seed_hex(worker_id)
    rng = random.Random(int(seed_hex, 16))
    buf = _allocate(rng, m)
    t_alloc = tl.now_ns()
    sparse = hashlib.sha256()
    for sweep in range(sweeps):
        table = bytes(rng.sample(range(256), 256))
        for _ in range(PASSES):
            stride = STRIDES[rng.randrange(len(STRIDES))]
            offsets = list(range(stride))
            rng.shuffle(offsets)
            for o in offsets:
                buf[o::stride] = array("Q", buf[o::stride].tobytes().translate(table))
        sparse.update(buf[sweep % SPARSE_STEP::SPARSE_STEP])
    t_sweeps = tl.now_ns()
    final = hashlib.sha256(buf).hexdigest()
    traffic = 2 * sweeps * PASSES * m * tl.cacheline_bytes()   # one line in + one line out per word
    sweep_s = tl.ns_to_s(t_sweeps - t_alloc)
    return tl.worker_envelope(worker_id, t_start, {
        "m_words": m, "buffer_bytes": WORD_BYTES * m, "sweeps": sweeps, "passes_per_sweep": PASSES,
        "t_alloc_s": tl.ns_to_s(t_alloc - t_start), "t_sweeps_s": sweep_s,
        "sparse_sha256": sparse.hexdigest(), "final_sha256": final,
        "est_line_traffic_bytes": traffic, "eff_bandwidth_GBps": traffic / sweep_s / 1e9})


def membw_reduce(results, p):
    rs = sorted(results, key=lambda r: r["worker_id"])
    h = hashlib.sha256()
    for r in rs:
        h.update(f"{r['worker_id']}:{r['final_sha256']}:{r['sparse_sha256']};".encode())
    return {"digest": h.hexdigest(), "result": {
        "total_footprint_bytes": sum(r["buffer_bytes"] for r in rs),
        "per_worker_GBps": [round(r["eff_bandwidth_GBps"], 3) for r in rs]}}


def bandwidth_enrich(rec):
    traffic = sum(w["est_line_traffic_bytes"] for w in rec["workers"])
    return {"aggregate_eff_GBps": traffic / rec["T_parallel_s"] / 1e9}


def calibrate(log, target_s, p_max):
    probes = []
    for m, sweeps in PROBES:
        rec = tl.run_executor_trial(1, membw_worker, [(0, m, sweeps)], lambda res: membw_reduce(res, 1))
        w = rec["workers"][0]
        probes.append({"m_words": m, "sweeps": sweeps, "T_p_s": rec["T_p_s"], "t_alloc_s": w["t_alloc_s"],
                       "t_sweeps_s": w["t_sweeps_s"], "s_per_word_sweep": w["t_sweeps_s"] / (m * sweeps),
                       "s_per_word_alloc": w["t_alloc_s"] / m, "overhead_s": rec["T_p_s"] - tl.worker_seconds(w)})
    last = probes[-1]
    per_word = SWEEPS * last["s_per_word_sweep"] + last["s_per_word_alloc"]
    m1 = int((target_s - last["overhead_s"]) / per_word) // M_ALIGN * M_ALIGN
    footprint = p_max * WORD_BYTES * m1
    budget = MEMORY_BUDGET_FRACTION * tl.memsize_bytes()
    if footprint > budget:
        raise SystemExit(f"p={p_max} footprint {footprint / 1e9:.2f} GB exceeds budget {budget / 1e9:.2f} GB")
    log.write({"type": "calibration", "W1_name": "M1", "W1": m1, "target_s": target_s,
               "predicted_T1_s": m1 * per_word + last["overhead_s"], "probes": probes,
               "buffer_bytes_per_worker": WORD_BYTES * m1, "footprint_at_pmax_bytes": footprint})
    return m1


def main():
    args = tl.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = tl.parse_ps(args.ps)
    log = tl.start_log(args.log, "task2", {"trials": args.trials, "ps": ps, "sweeps": SWEEPS,
                                           "passes_per_sweep": PASSES, "strides": STRIDES,
                                           "target_s": args.target_s})
    m1 = args.w1 or calibrate(log, args.target_s, max(ps))
    print(f"[task2] M1 = {m1} words = {WORD_BYTES * m1 / 2**20:.1f} MiB per worker", flush=True)
    records = tl.run_weak_series(
        log, ps, args.trials, "strided_rmw",
        make_args=lambda p: [(wid, m1) for wid in range(p)],
        worker_fn=membw_worker, reduce_fn=membw_reduce,
        extra={"W1_name": "M1", "W1": m1}, enrich=bandwidth_enrich)
    tl.log_summary(log, records)


if __name__ == "__main__":
    main()
