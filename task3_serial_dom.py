"""Task 3 - parallel candidate extraction + centralized serial merge (expanding alpha_p).

Worker w hashes K1 candidates (an 8-round SHA-256 chain over seed_w || i) and keeps
those whose first digest byte < 16 (1/16). A kept candidate becomes the 64-bit
record  key32 << 32 | w << 29 | i  where key32 is the next 32 digest bits; the
worker sorts its run locally. The parent then runs ONE single-threaded pass over
all p*K1/16 records: a p-way merge sort (heapq.merge), deduplication on key32
(truncated-hash collisions), and a p x p cross-correlation matrix counting
collisions between worker streams, followed by a SHA-256 of the merged state.
That pass is O(n log p) with n = p*K1/16, so alpha_p = (T_setup + T_reduce)/T_p
grows with p.
"""
import hashlib
import heapq
import json
from array import array

import telemetry_lib as tl

LOG = "logs/task3.jsonl"
TRIALS = 2
TARGET_S = 150.0
ROUNDS = 8
KEEP_BELOW = 16
KEY_SHIFT = 32
WID_SHIFT = 29
WID_MASK = 7
INDEX_LIMIT = 1 << WID_SHIFT
PROBES = (50_000, None)
PROBE_SECONDS = 8.0


def collide_worker(worker_id, k):
    if k >= INDEX_LIMIT:
        raise ValueError(f"K1={k} does not fit in {WID_SHIFT} index bits")
    t_start = tl.now_ns()
    seed = bytes.fromhex(tl.worker_seed_hex(worker_id))
    sha = hashlib.sha256
    tag = worker_id << WID_SHIFT
    more_rounds = range(ROUNDS - 1)
    kept = []
    append = kept.append
    for i in range(k):
        d = sha(seed + i.to_bytes(8, "little")).digest()
        for _ in more_rounds:
            d = sha(d).digest()
        if d[0] < KEEP_BELOW:
            append((int.from_bytes(d[1:5], "big") << KEY_SHIFT) | tag | i)
    t_gen = tl.now_ns()
    kept.sort()
    run = array("Q", kept)
    t_sort = tl.now_ns()
    return tl.worker_envelope(worker_id, t_start, {
        "k": k, "kept": len(run), "t_generate_s": tl.ns_to_s(t_gen - t_start),
        "t_local_sort_s": tl.ns_to_s(t_sort - t_gen), "run": run})


def _correlate(members, corr):
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            lo, hi = sorted((members[a], members[b]))
            corr[lo][hi] += 1


def global_reduce(results, p):
    runs = [r["run"] for r in sorted(results, key=lambda r: r["worker_id"])]
    corr = [[0] * p for _ in range(p)]
    merged = array("Q")
    keep = merged.append
    prev_key, first_w, members, collision_groups = -1, -1, None, 0
    for v in heapq.merge(*runs):
        key = v >> KEY_SHIFT
        if key == prev_key:
            if members is None:
                members = [first_w]
            members.append((v >> WID_SHIFT) & WID_MASK)
            continue
        if members is not None:
            _correlate(members, corr)
            collision_groups += 1
            members = None
        keep(v)
        prev_key, first_w = key, (v >> WID_SHIFT) & WID_MASK
    if members is not None:
        _correlate(members, corr)
        collision_groups += 1
    n_in = sum(len(r) for r in runs)
    h = hashlib.sha256(merged)
    h.update(json.dumps(corr).encode())
    return {"digest": h.hexdigest(), "result": {
        "records_in": n_in, "records_unique": len(merged), "duplicates_removed": n_in - len(merged),
        "collision_groups": collision_groups, "cross_correlation": corr}}


def calibrate(log, target_s):
    probes, k = [], PROBES[0]
    for _ in PROBES:
        rec = tl.run_executor_trial(1, collide_worker, [(0, k)], lambda res: global_reduce(res, 1), ("run",))
        w = rec["workers"][0]
        probes.append({"k": k, "kept": w["kept"], "T_p_s": rec["T_p_s"], "T_setup_s": rec["T_setup_s"],
                       "s_per_candidate": tl.worker_seconds(w) / k,
                       "s_per_record_reduce": rec["T_reduce_s"] / max(w["kept"], 1)})
        k = int(min(PROBE_SECONDS, target_s / 10) / probes[-1]["s_per_candidate"])
    last = probes[-1]
    keep_fraction = last["kept"] / last["k"]
    per_candidate = last["s_per_candidate"] + keep_fraction * last["s_per_record_reduce"]
    k1 = int((target_s - last["T_setup_s"]) / per_candidate)
    log.write({"type": "calibration", "W1_name": "K1", "W1": k1, "target_s": target_s,
               "predicted_T1_s": k1 * per_candidate + last["T_setup_s"], "probes": probes,
               "keep_fraction": keep_fraction})
    return k1


def main():
    args = tl.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = tl.parse_ps(args.ps)
    log = tl.start_log(args.log, "task3", {"trials": args.trials, "ps": ps, "rounds": ROUNDS,
                                           "keep_fraction": KEEP_BELOW / 256, "target_s": args.target_s})
    k1 = args.w1 or calibrate(log, args.target_s)
    print(f"[task3] K1 = {k1} candidates per worker", flush=True)
    records = tl.run_weak_series(
        log, ps, args.trials, "merge_dedup_xcorr",
        make_args=lambda p: [(wid, k1) for wid in range(p)],
        worker_fn=collide_worker, reduce_fn=global_reduce,
        extra={"W1_name": "K1", "W1": k1}, heavy_keys=("run",))
    tl.log_summary(log, records)


if __name__ == "__main__":
    main()
