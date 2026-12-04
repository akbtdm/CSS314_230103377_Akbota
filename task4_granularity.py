"""Task 4 - heavy-tailed Mandelbrot workload: static vs medium vs fine-grained dynamic chunks.

M tasks = 128-pixel row segments of the escape-time image of the asymmetric window
x in [-2.0, 0.5], y in [0.0, 1.25] (upper half-plane only), MAX_ITER = 1000. Segments that
cross the set cost up to 128*1000 iterations, most others a few hundred, so per-task cost is
heavy-tailed, and the expensive rows sit next to the real axis = at the START of the task
list. Pool.map hands out chunks from one shared task queue (self-scheduling):
  static  chunksize = M // p        -> one contiguous block per worker (stragglers)
  medium  chunksize = M // (8 * p)
  fine    chunksize = 1             -> fully dynamic, max queue/pickle traffic
The output digest is SHA-256 over all iteration counts in task order (identical for all runs).
"""
import math
import multiprocessing as mp
import os
import statistics
from array import array

import kf_common as kc

LOG = "logs/task4.jsonl"
TARGET_S = 240.0
MAX_ITER = 1000
SEG = 128
X0, X1, Y0, Y1 = -2.0, 0.5, 0.0, 1.25
H_ALIGN = 64
PROBE_H = 256
PS = (2, 4, 8)
REGIMES = ("static", "medium", "fine")


def geometry(h):
    w = 2 * h
    return w, w // SEG, h * (w // SEG)


def mandel_task(job):
    t, h = job
    w, per_row, _ = geometry(h)
    row, seg = divmod(t, per_row)
    t0 = kc.now_ns()
    cy = Y0 + (Y1 - Y0) * (row + 0.5) / h
    out = array("H")
    for col in range(seg * SEG, seg * SEG + SEG):
        cx = X0 + (X1 - X0) * (col + 0.5) / w
        x = y = 0.0
        it = 0
        while it < MAX_ITER:
            x2 = x * x
            y2 = y * y
            if x2 + y2 > 4.0:
                break
            y = 2.0 * x * y + cy
            x = x2 - y2 + cx
            it += 1
        out.append(it)
    return out.tobytes(), os.getpid(), kc.now_ns() - t0


def chunksize_for(regime, m, p):
    return {"static": max(1, m // p), "medium": max(1, m // (8 * p)), "fine": 1}[regime]


def run_regime(h, p, regime):
    _, _, m = geometry(h)
    cs = chunksize_for(regime, m, p)
    ctx = mp.get_context("spawn")
    barrier, pid_queue, report_barrier = ctx.Barrier(p + 1), ctx.Queue(), ctx.Barrier(p)
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    pool = ctx.Pool(p, initializer=kc.pool_worker_init, initargs=(barrier, pid_queue, report_barrier))
    try:
        barrier.wait(kc.BARRIER_TIMEOUT_S)
        pids = sorted(pid_queue.get(timeout=kc.BARRIER_TIMEOUT_S) for _ in range(p))
        t1 = kc.now_ns()
        results = pool.map(mandel_task, [(t, h) for t in range(m)], chunksize=cs)
        t2 = kc.now_ns()
        reports = {r["pid"]: r for r in pool.map(kc.report_rusage, range(p), chunksize=1)}
    except BaseException:
        pool.terminate()
        raise
    pool.close()
    pool.join()
    digest = kc.sha256_parts(r[0] for r in results)
    busy = {pid: 0 for pid in pids}
    tasks = {pid: 0 for pid in pids}
    for _, pid, ns in results:
        busy[pid] += ns
        tasks[pid] += 1
    costs = [ns for _, _, ns in results]
    t3 = kc.now_ns()
    loads = [kc.ns_to_s(v) for v in busy.values()]
    return {"parent_pid": os.getpid(), "worker_pids": pids, **kc.phases(t0, t1, t2, t3),
            "parent_delta": kc.snapshot_delta(s0, kc.snapshot()),
            "workers": [{"pid": pid, "tasks": tasks[pid], "busy_s": kc.ns_to_s(busy[pid]),
                         "process_time_ns": reports[pid]["process_time_ns"],
                         "rusage_self": reports[pid]["rusage_self"]} for pid in pids],
            "digest_sha256": digest, "regime": regime, "chunksize": cs, "M": m,
            "load_imbalance_lambda": max(loads) / statistics.mean(loads) if statistics.mean(loads) else None,
            "task_cost_us": {"mean": statistics.mean(costs) / 1e3, "median": statistics.median(costs) / 1e3,
                             "p99": sorted(costs)[int(0.99 * (len(costs) - 1))] / 1e3, "max": max(costs) / 1e3},
            "result": {"h": h, "w": geometry(h)[0], "iterations_total": sum(sum(array("H", r[0])) for r in results)}}


def calibrate(log, target_s):
    probe = run_regime(PROBE_H, 1, "static")
    t_probe = probe["T_parallel_s"]
    h = int(PROBE_H * math.sqrt(target_s / t_probe)) // H_ALIGN * H_ALIGN
    log.write({"type": "calibration", "W_name": "M", "h": h, "M": geometry(h)[2], "target_s": target_s,
               "probe": {"h": PROBE_H, "M": geometry(PROBE_H)[2], "T_parallel_s": t_probe},
               "predicted_T1_s": t_probe * (h / PROBE_H) ** 2})
    return h


def main():
    args = kc.base_parser(__doc__.splitlines()[0], LOG, 1, TARGET_S).parse_args()
    ps = kc.parse_ps(args.ps)
    log = kc.start_log(args.log, "task4", {"ps": (1, *ps), "regimes": REGIMES, "max_iter": MAX_ITER,
                                           "segment_px": SEG, "window": [X0, X1, Y0, Y1], "target_s": args.target_s})
    h = args.w or calibrate(log, args.target_s)
    m = geometry(h)[2]
    print(f"[task4] image {geometry(h)[0]}x{h}, M = {m} segment tasks", flush=True)
    records = []
    baseline = run_regime(h, 1, "static")
    t1 = baseline["T_p_s"]
    common = {"workload": "M", "W": m, "trial": 1}
    records.append(kc.finish_trial(log, {"variant": "baseline_p1", "p": 1, **common}, baseline, t1))
    for p in ps:
        for regime in REGIMES:
            rec = run_regime(h, p, regime)
            records.append(kc.finish_trial(log, {"variant": f"chunks_{regime}", "p": p, **common}, rec, t1))
            print(f"         lambda={rec['load_imbalance_lambda']:.3f} chunksize={rec['chunksize']}", flush=True)
    kc.print_summary(records)


if __name__ == "__main__":
    main()
