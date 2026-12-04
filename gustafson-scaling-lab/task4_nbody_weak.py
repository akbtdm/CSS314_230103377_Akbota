"""Task 4 - iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1), IPC vs SharedMemory.

All-pairs softened gravity, leapfrog KDK, 25 timesteps. Worker k owns particles
[k*N/p, (k+1)*N/p), so per-worker work N^2/p = N1^2 stays constant.
  (a) ipc_pool_map : the parent integrates and, every timestep, pickles the full
      coordinate + mass arrays into Pool.map (one job per worker).
  (b) shm_barrier  : positions/velocities/accelerations/masses live in
      multiprocessing.shared_memory.SharedMemory; each worker integrates its own
      block and synchronises with multiprocessing.Barrier(p) (2 waits per step).
Both variants perform the identical floating-point operations per particle, so
their final SHA-256 digests (positions + velocities) must match for every p.
"""
import hashlib
import math
import multiprocessing as mp
import os
import random
from array import array
from multiprocessing import shared_memory

import telemetry_lib as tl

LOG = "logs/task4.jsonl"
TRIALS = 1
TARGET_S = 160.0
STEPS = 25
DT = 1e-3
HALF_DT = 0.5 * DT
EPS2 = 1e-3
VARIANTS = ("ipc_pool_map", "shm_barrier")
WAIT_TIMEOUT_S = 3600
PROBE_FIRST_N = 1000
PROBE_SECONDS = 6.0


# ---------------------------------------------------------------- physics (shared by both variants)
def initial_state(n):
    rng = random.Random(int(tl.worker_seed_hex("nbody-init"), 16))
    pos = array("d", [rng.uniform(-1.0, 1.0) for _ in range(3 * n)])      # SoA: x[0:n] y[n:2n] z[2n:3n]
    vel = array("d", [rng.uniform(-0.05, 0.05) for _ in range(3 * n)])
    mass = array("d", [1.0 / n] * n)
    return pos, vel, mass


def accel_block(xs, ys, zs, ms, lo, hi):
    pts = list(zip(xs, ys, zs, ms))
    sqrt = math.sqrt
    eps2 = EPS2
    out_x, out_y, out_z = [], [], []
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        ax = ay = az = 0.0
        for xj, yj, zj, mj in pts:
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            f = mj / (r2 * sqrt(r2))
            ax += f * dx
            ay += f * dy
            az += f * dz
        out_x.append(ax)
        out_y.append(ay)
        out_z.append(az)
    return out_x, out_y, out_z


def kick(vel, acc, n, lo, hi):
    for base in (0, n, 2 * n):
        for i in range(base + lo, base + hi):
            vel[i] = vel[i] + HALF_DT * acc[i]


def drift(pos, vel, n, lo, hi):
    for base in (0, n, 2 * n):
        for i in range(base + lo, base + hi):
            pos[i] = pos[i] + DT * vel[i]


def store_acc(acc, n, lo, hi, ax, ay, az):
    acc[lo:hi] = array("d", ax)
    acc[n + lo:n + hi] = array("d", ay)
    acc[2 * n + lo:2 * n + hi] = array("d", az)


def forces_from(pos, ms, n, lo, hi):
    return accel_block(pos[0:n].tolist(), pos[n:2 * n].tolist(), pos[2 * n:3 * n].tolist(), ms, lo, hi)


def blocks_for(n, p):
    return [(k * n // p, (k + 1) * n // p) for k in range(p)]


def momentum(vel, mass, n):
    return [math.fsum(mass[i] * vel[base + i] for i in range(n)) for base in (0, n, 2 * n)]


def state_digest(pos_bytes, vel_bytes):
    return hashlib.sha256(pos_bytes + vel_bytes).hexdigest()


# ---------------------------------------------------------------- (a) Pool.map IPC
def ipc_task(job):
    pos, mass, n, lo, hi = job
    t0 = tl.now_ns()
    ax, ay, az = forces_from(pos, mass.tolist(), n, lo, hi)
    return {"lo": lo, "hi": hi, "ax": ax, "ay": ay, "az": az, "pid": os.getpid(),
            "compute_ns": tl.now_ns() - t0, "rusage": tl.rusage()}


def _ipc_forces(pool, pos, mass, acc, n, blocks, stats):
    jobs = [(pos, mass, n, lo, hi) for lo, hi in blocks]
    t_map = tl.now_ns()
    results = pool.map(ipc_task, jobs, chunksize=1)
    wall = tl.now_ns() - t_map
    t_store = tl.now_ns()
    for r in results:
        store_acc(acc, n, r["lo"], r["hi"], r["ax"], r["ay"], r["az"])
        per = stats["per_pid"].setdefault(r["pid"], {"pid": r["pid"], "tasks": 0, "compute_ns": 0})
        per["tasks"] += 1
        per["compute_ns"] += r["compute_ns"]
        per["rusage"] = r["rusage"]
    stats["serial_ns"] += tl.now_ns() - t_store
    stats["comm_ns"] += wall - max(r["compute_ns"] for r in results)
    stats["bytes_pickled_out"] += len(jobs) * 8 * (len(pos) + len(mass))


def run_ipc(p, n):
    ctx = mp.get_context("spawn")
    barrier, pid_queue = ctx.Barrier(p + 1), ctx.Queue()
    self0, kids0 = tl.rusage(), tl.rusage(tl.resource.RUSAGE_CHILDREN)
    t0 = tl.now_ns()
    pos, vel, mass = initial_state(n)
    acc = array("d", bytes(24 * n))
    pool = ctx.Pool(p, initializer=tl.pool_worker_init, initargs=(barrier, pid_queue))
    stats = {"serial_ns": 0, "comm_ns": 0, "bytes_pickled_out": 0, "per_pid": {}}
    try:
        barrier.wait(tl.BARRIER_TIMEOUT_S)
        worker_pids = sorted(pid_queue.get(timeout=tl.BARRIER_TIMEOUT_S) for _ in range(p))
        t1 = tl.now_ns()
        blocks = blocks_for(n, p)
        _ipc_forces(pool, pos, mass, acc, n, blocks, stats)
        for _ in range(STEPS):
            t_s = tl.now_ns()
            kick(vel, acc, n, 0, n)
            drift(pos, vel, n, 0, n)
            stats["serial_ns"] += tl.now_ns() - t_s
            _ipc_forces(pool, pos, mass, acc, n, blocks, stats)
            t_s = tl.now_ns()
            kick(vel, acc, n, 0, n)
            stats["serial_ns"] += tl.now_ns() - t_s
        t2 = tl.now_ns()
    except BaseException:
        pool.terminate()
        raise
    pool.close()
    pool.join()
    digest = state_digest(pos.tobytes(), vel.tobytes())
    mom = momentum(vel, mass, n)
    t3 = tl.now_ns()
    workers = [{"worker_id": i, **w, "compute_s": tl.ns_to_s(w["compute_ns"])}
               for i, w in enumerate(sorted(stats["per_pid"].values(), key=lambda w: w["pid"]))]
    return _record(p, n, worker_pids, (t0, t1, t2, t3), self0, kids0, workers, digest, mom, {
        "T_serial_inloop_s": tl.ns_to_s(stats["serial_ns"]),
        "T_comm_s": tl.ns_to_s(stats["comm_ns"]),
        "bytes_pickled_out": stats["bytes_pickled_out"]})


# ---------------------------------------------------------------- (b) SharedMemory + Barrier(p)
def _attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:                       # Python < 3.13 has no track=
        return shared_memory.SharedMemory(name=name)


def _wait_ns(barrier):
    t = tl.now_ns()
    barrier.wait(WAIT_TIMEOUT_S)
    return tl.now_ns() - t


def _shm_forces(pos, acc, ms, n, lo, hi):
    t = tl.now_ns()
    ax, ay, az = forces_from(pos, ms, n, lo, hi)
    store_acc(acc, n, lo, hi, ax, ay, az)
    return tl.now_ns() - t


def shm_worker(wid, names, n, lo, hi, barrier, ready_q, start_evt, result_q):
    t_start = tl.now_ns()
    shms = [_attach(name) for name in names]
    pos, vel, acc, mass = (s.buf.cast("d") for s in shms)
    comp = wait = kd = 0
    try:
        ms = mass[0:n].tolist()
        ready_q.put(os.getpid())
        start_evt.wait(WAIT_TIMEOUT_S)
        comp += _shm_forces(pos, acc, ms, n, lo, hi)
        wait += _wait_ns(barrier)                 # nobody drifts before every a(x0) is read
        for _ in range(STEPS):
            t = tl.now_ns()
            kick(vel, acc, n, lo, hi)
            drift(pos, vel, n, lo, hi)
            kd += tl.now_ns() - t
            wait += _wait_ns(barrier)             # all positions updated
            comp += _shm_forces(pos, acc, ms, n, lo, hi)
            t = tl.now_ns()
            kick(vel, acc, n, lo, hi)
            kd += tl.now_ns() - t
            wait += _wait_ns(barrier)             # all reads done before the next drift
    finally:
        for view in (pos, vel, acc, mass):
            view.release()
        for s in shms:
            s.close()
    result_q.put(tl.worker_envelope(wid, t_start, {
        "lo": lo, "hi": hi, "compute_s": tl.ns_to_s(comp),
        "barrier_wait_s": tl.ns_to_s(wait), "kick_drift_s": tl.ns_to_s(kd)}))


def _create_shm(arrays):
    shms = []
    for a in arrays:
        nbytes = 8 * len(a)
        s = shared_memory.SharedMemory(create=True, size=nbytes)
        s.buf[:nbytes] = a.tobytes()
        shms.append(s)
    return shms


def run_shm(p, n):
    ctx = mp.get_context("spawn")
    self0, kids0 = tl.rusage(), tl.rusage(tl.resource.RUSAGE_CHILDREN)
    t0 = tl.now_ns()
    pos, vel, mass = initial_state(n)
    shms = _create_shm((pos, vel, array("d", bytes(24 * n)), mass))
    barrier, ready_q, result_q, start_evt = ctx.Barrier(p), ctx.Queue(), ctx.Queue(), ctx.Event()
    names = [s.name for s in shms]
    procs = [ctx.Process(target=shm_worker, args=(wid, names, n, lo, hi, barrier, ready_q, start_evt, result_q))
             for wid, (lo, hi) in enumerate(blocks_for(n, p))]
    try:
        for proc in procs:
            proc.start()
        worker_pids = sorted(ready_q.get(timeout=tl.BARRIER_TIMEOUT_S) for _ in procs)
        t1 = tl.now_ns()
        start_evt.set()
        workers = sorted((result_q.get(timeout=WAIT_TIMEOUT_S) for _ in procs), key=lambda w: w["worker_id"])
        t2 = tl.now_ns()
        for proc in procs:
            proc.join()
        nbytes = 24 * n
        final_pos = array("d", bytes(shms[0].buf[:nbytes]))
        final_vel = array("d", bytes(shms[1].buf[:nbytes]))
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for s in shms:
            s.close()
            s.unlink()
    digest = state_digest(final_pos.tobytes(), final_vel.tobytes())
    mom = momentum(final_vel, mass, n)
    t3 = tl.now_ns()
    return _record(p, n, worker_pids, (t0, t1, t2, t3), self0, kids0, workers, digest, mom, {
        "T_serial_inloop_s": 0.0,
        "T_comm_s": sum(w["barrier_wait_s"] for w in workers) / p,
        "bytes_pickled_out": 0})


# ---------------------------------------------------------------- shared bookkeeping
def _record(p, n, worker_pids, stamps, self0, kids0, workers, digest, mom, extra):
    t0, t1, t2, t3 = stamps
    return {"parent_pid": os.getpid(), "worker_pids": worker_pids,
            "t0_ns": t0, "t_setup_end_ns": t1, "t_parallel_end_ns": t2, "t_end_ns": t3,
            "T_setup_s": tl.ns_to_s(t1 - t0), "T_parallel_s": tl.ns_to_s(t2 - t1),
            "T_reduce_s": tl.ns_to_s(t3 - t2), "T_p_s": tl.ns_to_s(t3 - t0),
            "rusage_parent_delta": tl.rusage_delta(self0, tl.rusage()),
            "rusage_children_delta": tl.rusage_delta(kids0, tl.rusage(tl.resource.RUSAGE_CHILDREN)),
            "workers": workers, "digest_sha256": digest,
            "result": {"N": n, "final_momentum": mom}, **extra}


def probe_worker(worker_id, n):
    t_start = tl.now_ns()
    pos, _, mass = initial_state(n)
    t_c = tl.now_ns()
    forces_from(pos, mass.tolist(), n, 0, n)
    compute_s = tl.ns_to_s(tl.now_ns() - t_c)
    return tl.worker_envelope(worker_id, t_start, {"n": n, "compute_s": compute_s, "s_per_pair": compute_s / n ** 2})


def calibrate(log, target_s):
    probes, n = [], PROBE_FIRST_N
    for _ in range(2):
        rec = tl.run_executor_trial(1, probe_worker, [(0, n)],
                                    lambda res: {"digest": "0" * 64, "result": {}})
        w = rec["workers"][0]
        probes.append({"n": n, "compute_s": w["compute_s"], "s_per_pair": w["s_per_pair"], "T_p_s": rec["T_p_s"]})
        n = int(math.sqrt(min(PROBE_SECONDS, target_s / 10) / w["s_per_pair"]))
    per_pair = probes[-1]["s_per_pair"]
    n1 = int(round(math.sqrt(target_s / ((STEPS + 1) * per_pair))))
    log.write({"type": "calibration", "W1_name": "N1", "W1": n1, "target_s": target_s,
               "force_evaluations": STEPS + 1, "predicted_T1_s": (STEPS + 1) * per_pair * n1 ** 2,
               "probes": probes})
    return n1


def main():
    args = tl.base_parser(__doc__.splitlines()[0], LOG, TRIALS, TARGET_S).parse_args()
    ps = tl.parse_ps(args.ps)
    log = tl.start_log(args.log, "task4", {"trials": args.trials, "ps": ps, "steps": STEPS, "dt": DT,
                                           "eps2": EPS2, "variants": VARIANTS, "target_s": args.target_s})
    n1 = args.w1 or calibrate(log, args.target_s)
    print(f"[task4] N1 = {n1} particles", flush=True)
    runners = {"ipc_pool_map": run_ipc, "shm_barrier": run_shm}
    records = []
    for rep in range(1, args.trials + 1):
        t1_ref = {}
        for p in ps:
            n = int(round(math.sqrt(p) * n1))
            for variant in VARIANTS:
                rec = runners[variant](p, n)
                if p == 1:
                    t1_ref[variant] = rec["T_p_s"]
                serial = rec["T_setup_s"] + rec["T_reduce_s"] + rec["T_serial_inloop_s"]
                full = {"type": "trial", "variant": variant, "trial": rep, "p": p, "W1_name": "N1", "W1": n1,
                        "N_p": n, "W_ratio": (n / n1) ** 2, **rec,
                        **tl.weak_metrics(p, t1_ref[variant], rec["T_p_s"], serial)}
                stamped = log.write(full)
                print(tl.fmt_trial(stamped) + f" comm={rec['T_comm_s']:.3f}s", flush=True)
                records.append(stamped)
    tl.log_summary(log, records)


if __name__ == "__main__":
    main()
