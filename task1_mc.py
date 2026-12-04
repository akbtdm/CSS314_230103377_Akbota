"""Task 1 - calibration + embarrassingly parallel weak scaling (randomized QMC path integral).

Each worker integrates N1 Brownian trajectories (64 steps on [0, 1]) of the
Feynman-Kac weight exp(-1/2 * int_0^1 B_t^2 dt), whose exact expectation is
1/sqrt(cosh 1) (Cameron-Martin). Points come from a randomly shifted Kronecker
(Richtmyer) lattice, mapped to normals by the inverse CDF; each worker's shift
is seeded from sha256(f"{nodename}:{login}:{worker_id}"). Sums are compensated
(Fast2Sum) in the worker and combined with math.fsum in the parent.
"""
import hashlib
import json
import math
import random
import statistics
from statistics import NormalDist

import telemetry_lib as tl

LOG = "logs/task1.jsonl"
TRIALS = 3
TARGET_S = 195.0
WINDOW_S = (180.0, 210.0)            # handout window for T1(N1); scaled if --target-s is changed
MAX_RECALIBRATIONS = 3
STEPS = 64
HORIZON = 1.0
EXACT = 1.0 / math.sqrt(math.cosh(HORIZON))
PROBE_FIRST_N = 20_000
PROBE_SECONDS = 8.0


def _first_primes(k):
    primes, candidate = [], 2
    while len(primes) < k:
        if all(candidate % q for q in primes if q * q <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


ALPHAS = tuple(math.sqrt(q) % 1.0 for q in _first_primes(STEPS))


def _path_weights(shift, n):
    """Return compensated sums of w and w^2 over n lattice trajectories."""
    inv = NormalDist().inv_cdf
    exp = math.exp
    alphas = ALPHAS
    u = list(shift)
    sq_dt = math.sqrt(HORIZON / STEPS)
    half_dt = 0.5 * HORIZON / STEPS
    steps = range(STEPS)
    s = c = q = cq = 0.0
    for _ in range(n):
        b = v_prev = acc = 0.0
        for j in steps:
            x = u[j] + alphas[j]
            if x >= 1.0:
                x -= 1.0
                if x <= 0.0:
                    x = 1e-300
            u[j] = x
            b += sq_dt * inv(x)
            v = 0.5 * b * b
            acc += v_prev + v
            v_prev = v
        w = exp(-half_dt * acc)          # trapezoid rule for int V(B_t) dt
        t = s + w
        c += (s - t) + w
        s = t
        w2 = w * w
        t = q + w2
        cq += (q - t) + w2
        q = t
    return s + c, q + cq


def mc_worker(worker_id, n):
    t_start = tl.now_ns()
    seed_hex = tl.worker_seed_hex(worker_id)
    rng = random.Random(int(seed_hex, 16))
    shift = [rng.random() for _ in range(STEPS)]
    total, total_sq = _path_weights(shift, n)
    return tl.worker_envelope(worker_id, t_start, {
        "n": n, "seed_sha256": seed_hex, "sum_hex": total.hex(), "sumsq_hex": total_sq.hex()})


def mc_reduce(results, p):
    rs = sorted(results, key=lambda r: r["worker_id"])
    n_total = sum(r["n"] for r in rs)
    sums = [float.fromhex(r["sum_hex"]) for r in rs]
    estimate = math.fsum(sums) / n_total
    if p > 1:
        means = [s / r["n"] for s, r in zip(sums, rs)]
        std_error, kind = statistics.stdev(means) / math.sqrt(p), "rqmc_independent_shifts"
    else:
        second = float.fromhex(rs[0]["sumsq_hex"]) / n_total
        std_error, kind = math.sqrt(max(second - estimate ** 2, 0.0) / n_total), "iid_mc_bound"
    state = {"p": p, "steps": STEPS, "n": [r["n"] for r in rs],
             "sums": [r["sum_hex"] for r in rs], "estimate": estimate.hex()}
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return {"digest": digest, "result": {
        "estimate": estimate, "exact": EXACT, "abs_error": abs(estimate - EXACT),
        "std_error": std_error, "std_error_kind": kind, "trajectories": n_total}}


def _single_run(n):
    return tl.run_executor_trial(1, mc_worker, [(0, n)], lambda res: mc_reduce(res, 1))


def calibrate(log, target_s):
    """Probe the per-trajectory cost, then confirm with a full-size p=1 run in the window."""
    probes, n = [], PROBE_FIRST_N
    for _ in range(2):
        rec = _single_run(n)
        compute_s = tl.worker_seconds(rec["workers"][0])
        probes.append({"n": n, "T_p_s": rec["T_p_s"], "compute_s": compute_s, "s_per_traj": compute_s / n})
        n = max(n, int(min(PROBE_SECONDS, target_s / 10) / (compute_s / n)))
    n1 = int(target_s / probes[-1]["s_per_traj"])
    window = tuple(w * target_s / TARGET_S for w in WINDOW_S)
    checks = []
    for _ in range(MAX_RECALIBRATIONS):
        rec = _single_run(n1)
        checks.append({"N1": n1, "T_p_s": rec["T_p_s"], "digest_sha256": rec["digest_sha256"],
                       "worker_pids": rec["worker_pids"], "workers": rec["workers"]})
        print(f"[task1] calibration check N1={n1} -> T1={rec['T_p_s']:.2f}s", flush=True)
        if window[0] <= rec["T_p_s"] <= window[1]:
            break
        n1 = int(n1 * target_s / rec["T_p_s"])
    else:
        raise SystemExit(f"calibration did not land T1 in {window}")
    log.write({"type": "calibration", "W1_name": "N1", "W1": n1, "target_s": target_s,
               "window_s": list(window), "probes": probes, "full_checks": checks})
    return n1


def main():
    args = tl.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = tl.parse_ps(args.ps)
    log = tl.start_log(args.log, "task1", {"trials": args.trials, "ps": ps, "steps": STEPS,
                                           "target_s": args.target_s, "window_s": WINDOW_S})
    n1 = args.w1 or calibrate(log, args.target_s)
    print(f"[task1] N1 = {n1} trajectories per worker", flush=True)
    records = tl.run_weak_series(
        log, ps, args.trials, "rqmc_path_integral",
        make_args=lambda p: [(wid, n1) for wid in range(p)],
        worker_fn=mc_worker, reduce_fn=mc_reduce, extra={"W1_name": "N1", "W1": n1})
    tl.log_summary(log, records)


if __name__ == "__main__":
    main()
