"""Task 2 - stencil relaxation with Pool.map: pickle serialization & IPC pipe saturation.

A flat bytearray of L cells (seeded from the machine identity) is relaxed for 500 steps
with the integer Jacobi stencil  new[i] = (a[i-1] + 2*a[i] + a[i+1] + 2) >> 2  on the
interior; the two end cells are fixed (Dirichlet). The interior is split into p contiguous
slices. Every step the parent pickles each slice plus its two ghost cells into Pool.map and
re-assembles the returned slices, so per step ~2*L bytes cross the pipes and are copied in
user space - the overhead that makes e(p) climb with p.
"""
import multiprocessing as mp
import os
import random

import kf_common as kc

LOG = "logs/task2.jsonl"
TRIALS = 3
TARGET_S = 300.0
STEPS = 500
PS = (1, 2, 4, 8)
PROBE_CELLS = 1_000_000
PROBE_STEPS = 10


def initial_grid(cells):
    return random.Random(int(kc.machine_seed_hex(), 16)).randbytes(cells)


def relax_segment(seg):
    """seg holds the slice plus one ghost cell on each side; returns the new slice."""
    return bytes([(l + 2 * c + r + 2) >> 2 for l, c, r in zip(seg[:-2], seg[1:-1], seg[2:])])


def interior_slices(cells, p):
    inner = cells - 2
    return [(1 + k * inner // p, 1 + (k + 1) * inner // p) for k in range(p)]


def ipc_task(seg):
    t0 = kc.now_ns()
    out = relax_segment(seg)
    return out, os.getpid(), kc.now_ns() - t0, kc.rusage()


def _step(pool, grid, bounds, stats):
    jobs = [grid[lo - 1:hi + 1] for lo, hi in bounds]
    t_map = kc.now_ns()
    results = pool.map(ipc_task, jobs, chunksize=1)
    wall = kc.now_ns() - t_map
    t_join = kc.now_ns()
    new_grid = grid[:1] + b"".join(r[0] for r in results) + grid[-1:]
    stats["parent_copy_ns"] += kc.now_ns() - t_join
    stats["comm_ns"] += wall - max(r[2] for r in results)
    stats["bytes_moved"] += sum(len(j) for j in jobs) + sum(len(r[0]) for r in results)
    for out, pid, ns, ru in results:
        w = stats["per_pid"].setdefault(pid, {"pid": pid, "tasks": 0, "compute_ns": 0})
        w["tasks"] += 1
        w["compute_ns"] += ns
        w["rusage_self"] = ru
    return new_grid


def run_ipc(cells, p, steps=STEPS):
    ctx = mp.get_context("spawn")
    barrier, pid_queue = ctx.Barrier(p + 1), ctx.Queue()
    s0 = kc.snapshot()
    t0 = kc.now_ns()
    grid = initial_grid(cells)
    bounds = interior_slices(cells, p)
    pool = ctx.Pool(p, initializer=kc.pool_worker_init, initargs=(barrier, pid_queue))
    stats = {"parent_copy_ns": 0, "comm_ns": 0, "bytes_moved": 0, "per_pid": {}}
    try:
        barrier.wait(kc.BARRIER_TIMEOUT_S)
        pids = sorted(pid_queue.get(timeout=kc.BARRIER_TIMEOUT_S) for _ in range(p))
        t1 = kc.now_ns()
        for _ in range(steps):
            grid = _step(pool, grid, bounds, stats)
        t2 = kc.now_ns()
    except BaseException:
        pool.terminate()
        raise
    pool.close()
    pool.join()
    digest = kc.sha256_parts([grid])
    t3 = kc.now_ns()
    workers = sorted(stats["per_pid"].values(), key=lambda w: w["pid"])
    return {"parent_pid": os.getpid(), "worker_pids": pids, **kc.phases(t0, t1, t2, t3),
            "parent_delta": kc.snapshot_delta(s0, kc.snapshot()), "workers": workers,
            "digest_sha256": digest, "T_comm_s": kc.ns_to_s(stats["comm_ns"]),
            "T_parent_copy_s": kc.ns_to_s(stats["parent_copy_ns"]), "bytes_moved": stats["bytes_moved"],
            "result": {"cells": cells, "steps": steps, "grid_sum": sum(grid)}}


def calibrate(log, target_s):
    probe = run_ipc(PROBE_CELLS, 1, PROBE_STEPS)
    per_cell_step = probe["T_parallel_s"] / (PROBE_CELLS * PROBE_STEPS)
    cells = int((target_s - probe["T_setup_s"]) / (STEPS * per_cell_step))
    log.write({"type": "calibration", "W_name": "L", "L": cells, "steps": STEPS, "target_s": target_s,
               "probe": {"cells": PROBE_CELLS, "steps": PROBE_STEPS, "T_p_s": probe["T_p_s"],
                         "s_per_cell_step": per_cell_step},
               "predicted_T1_s": cells * STEPS * per_cell_step + probe["T_setup_s"]})
    return cells


def main():
    args = kc.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = kc.parse_ps(args.ps)
    log = kc.start_log(args.log, "task2", {"trials": args.trials, "ps": (1, *ps), "steps": STEPS,
                                           "target_s": args.target_s})
    cells = args.w or calibrate(log, args.target_s)
    print(f"[task2] L = {cells} cells, {STEPS} steps", flush=True)
    records = []
    for rep in range(1, args.trials + 1):
        t1 = None
        for p in (1, *ps):
            rec = run_ipc(cells, p)
            t1 = rec["T_p_s"] if p == 1 else t1
            base = {"variant": "pool_map_ipc", "workload": "L", "W": cells, "p": p, "trial": rep}
            records.append(kc.finish_trial(log, base, rec, t1))
    kc.print_summary(records)


if __name__ == "__main__":
    main()
