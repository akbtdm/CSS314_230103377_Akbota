"""Shared telemetry, timing and JSONL logging for the Gustafson weak-scaling lab.

Standard library only. Every trial record carries the parent PID, every worker
PID, time.perf_counter_ns() timestamps, explicit phases (T_setup, T_parallel,
T_reduce), getrusage() of the parent, of the reaped children and of every
worker, and a SHA-256 digest of the final state.

Phase definitions used by tasks 1-3 (ProcessPoolExecutor):
  T_setup    pool creation + spawning p workers until all p are alive
             (each worker blocks on a Barrier(p+1) in its initializer)
  T_parallel barrier release -> last worker result received
  T_reduce   pool shutdown/join + global reduction + SHA-256 digest
  T_p        T_setup + T_parallel + T_reduce
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import platform
import pwd
import resource
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

BARRIER_TIMEOUT_S = 300
RUSAGE_FIELDS = ("ru_utime", "ru_stime", "ru_maxrss", "ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw")
MAXRSS_UNIT = "bytes" if sys.platform == "darwin" else "kilobytes"


def now_ns():
    return time.perf_counter_ns()


def ns_to_s(ns):
    return ns / 1e9


# ---------------------------------------------------------------- identity
def machine_login():
    """Login name for the seed. os.getlogin() as the handout asks; if the process
    has no login session (getlogin() fails, or reports 'root' for a non-root uid,
    as happens for processes started outside Terminal) fall back to the uid owner."""
    try:
        raw = os.getlogin()
    except OSError:
        raw = None
    if raw and not (raw == "root" and os.getuid() != 0):
        return raw, raw, "os.getlogin()"
    return pwd.getpwuid(os.getuid()).pw_name, raw, "pwd.getpwuid(os.getuid())"


def worker_seed_hex(worker_id):
    login = machine_login()[0]
    return hashlib.sha256(f"{os.uname().nodename}:{login}:{worker_id}".encode()).hexdigest()


def _sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"
    return out.stdout.strip() or None


def host_info():
    login, raw, source = machine_login()
    return {
        "nodename": os.uname().nodename,
        "login": login,
        "getlogin_raw": raw,
        "login_source": source,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "perf_cores": _sysctl("hw.perflevel0.physicalcpu"),
        "eff_cores": _sysctl("hw.perflevel1.physicalcpu"),
        "l2_perf_bytes": _sysctl("hw.perflevel0.l2cachesize"),
        "l2_eff_bytes": _sysctl("hw.perflevel1.l2cachesize"),
        "cacheline_bytes": _sysctl("hw.cachelinesize"),
        "memsize_bytes": _sysctl("hw.memsize"),
        "mp_start_method": "spawn",
        "ru_maxrss_unit": MAXRSS_UNIT,
    }


def cacheline_bytes():
    value = _sysctl("hw.cachelinesize")
    return int(value) if value and value.isdigit() else 64


def memsize_bytes():
    value = _sysctl("hw.memsize")
    return int(value) if value and value.isdigit() else 8 * 1024 ** 3


# ---------------------------------------------------------------- rusage
def rusage(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {f: getattr(r, f) for f in RUSAGE_FIELDS}


def rusage_delta(before, after):
    delta = {f: after[f] - before[f] for f in RUSAGE_FIELDS if f != "ru_maxrss"}
    delta["ru_maxrss_lifetime"] = after["ru_maxrss"]
    return delta


def worker_envelope(worker_id, t_start_ns, payload):
    """Telemetry every worker returns: identity, own timestamps, own getrusage()."""
    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "t_start_ns": t_start_ns,
        "t_end_ns": now_ns(),
        "rusage": rusage(),
        **payload,
    }


def worker_seconds(worker):
    return ns_to_s(worker["t_end_ns"] - worker["t_start_ns"])


def worker_spread(workers):
    times = [worker_seconds(w) for w in workers]
    return {
        "worker_time_min_s": min(times),
        "worker_time_max_s": max(times),
        "worker_time_median_s": statistics.median(times),
        "worker_peak_rss_sum": sum(w["rusage"]["ru_maxrss"] for w in workers),
    }


# ---------------------------------------------------------------- execution
def pool_worker_init(barrier, pid_queue):
    pid_queue.put(os.getpid())
    barrier.wait(BARRIER_TIMEOUT_S)


def run_executor_trial(p, worker_fn, task_args, reduce_fn, heavy_keys=()):
    """One weak-scaling trial on a fresh spawn-based ProcessPoolExecutor."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p + 1)
    pid_queue = ctx.Queue()
    self0, kids0 = rusage(), rusage(resource.RUSAGE_CHILDREN)
    t0 = now_ns()
    pool = ProcessPoolExecutor(max_workers=p, mp_context=ctx,
                               initializer=pool_worker_init, initargs=(barrier, pid_queue))
    try:
        futures = [pool.submit(worker_fn, *args) for args in task_args]
        barrier.wait(BARRIER_TIMEOUT_S)
        worker_pids = sorted(pid_queue.get(timeout=BARRIER_TIMEOUT_S) for _ in range(p))
        t1 = now_ns()
        results = [f.result() for f in futures]
        t2 = now_ns()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    reduced = reduce_fn(results)
    t3 = now_ns()
    task_pids = sorted(r["pid"] for r in results)
    return {
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "one_task_per_worker": task_pids == worker_pids,
        "t0_ns": t0, "t_setup_end_ns": t1, "t_parallel_end_ns": t2, "t_end_ns": t3,
        "T_setup_s": ns_to_s(t1 - t0),
        "T_parallel_s": ns_to_s(t2 - t1),
        "T_reduce_s": ns_to_s(t3 - t2),
        "T_p_s": ns_to_s(t3 - t0),
        "rusage_parent_delta": rusage_delta(self0, rusage()),
        "rusage_children_delta": rusage_delta(kids0, rusage(resource.RUSAGE_CHILDREN)),
        "workers": [{k: v for k, v in r.items() if k not in heavy_keys} for r in results],
        "digest_sha256": reduced["digest"],
        "result": reduced["result"],
    }


def weak_metrics(p, t1_ref_s, tp_s, t_serial_s):
    alpha = t_serial_s / tp_s
    e_weak = t1_ref_s / tp_s
    return {
        "T1_ref_s": t1_ref_s,
        "T_serial_s": t_serial_s,
        "alpha_p": alpha,
        "E_weak": e_weak,
        "S_scaled": p - alpha * (p - 1),
        "S_empirical": p * e_weak,
    }


def run_weak_series(log, ps, trials, variant, make_args, worker_fn, reduce_fn,
                    extra=None, heavy_keys=(), enrich=None):
    """Trial-major order (rep 1: p=1,2,4,8; rep 2: ...) so drift hits every p.
    E_weak uses the p=1 run of the same repetition as T1."""
    records = []
    for rep in range(1, trials + 1):
        t1_ref = None
        for p in ps:
            rec = run_executor_trial(p, worker_fn, make_args(p),
                                     lambda res, p=p: reduce_fn(res, p), heavy_keys)
            if p == 1:
                t1_ref = rec["T_p_s"]
            full = {"type": "trial", "variant": variant, "trial": rep, "p": p, "W_ratio": float(p),
                    **(extra or {}), **rec,
                    **weak_metrics(p, t1_ref, rec["T_p_s"], rec["T_setup_s"] + rec["T_reduce_s"]),
                    **worker_spread(rec["workers"])}
            if enrich:
                full.update(enrich(full))
            stamped = log.write(full)
            print(fmt_trial(stamped), flush=True)
            records.append(stamped)
    return records


# ---------------------------------------------------------------- logging / CLI
class JsonlLog:
    def __init__(self, path, task):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            raise SystemExit(f"{path} already exists - move it away so two runs never mix")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path, self.task = path, task

    def write(self, record):
        stamped = {"task": self.task, "ts_unix": time.time(),
                   "ts_iso": datetime.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                   **record}
        line = json.dumps(stamped, sort_keys=True, separators=(",", ":"))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return stamped


def base_parser(description, log, trials, target_s):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--log", default=log)
    ap.add_argument("--trials", type=int, default=trials)
    ap.add_argument("--target-s", type=float, default=target_s, help="calibration target for T1(W1)")
    ap.add_argument("--w1", type=int, default=0, help="skip calibration and use this W1")
    ap.add_argument("--ps", default="1,2,4,8")
    return ap


def parse_ps(text):
    ps = tuple(int(x) for x in text.split(","))
    if ps[0] != 1 or any(p < 1 or p > 8 for p in ps):
        raise SystemExit("--ps must start with 1 and stay within 1..8")
    return ps


def start_log(path, task, params):
    log = JsonlLog(path, task)
    log.write({"type": "run_start", "parent_pid": os.getpid(), "host": host_info(), "params": params})
    return log


def fmt_trial(r):
    return (f"[{r['task']}] {r['variant']} rep={r['trial']} p={r['p']} W/W1={r['W_ratio']:.3f} "
            f"Tp={r['T_p_s']:.2f}s setup={r['T_setup_s']:.3f} par={r['T_parallel_s']:.2f} "
            f"red={r['T_reduce_s']:.3f} alpha={r['alpha_p']:.5f} E={r['E_weak']:.3f} "
            f"S_scaled={r['S_scaled']:.3f} pE={r['S_empirical']:.3f} sha={r['digest_sha256'][:12]}")


def log_summary(log, records):
    groups = {}
    for r in records:
        groups.setdefault((r["variant"], r["p"]), []).append(r)
    t1 = {v: statistics.mean(x["T_p_s"] for x in rs) for (v, p), rs in groups.items() if p == 1}
    rows = []
    for (variant, p), rs in sorted(groups.items()):
        tp = statistics.mean(x["T_p_s"] for x in rs)
        alpha = statistics.mean(x["alpha_p"] for x in rs)
        e = t1[variant] / tp
        rows.append({"variant": variant, "p": p, "trials": len(rs), "W_ratio": rs[0]["W_ratio"],
                     "T_p_mean_s": tp, "alpha_mean": alpha, "E_weak": e,
                     "S_scaled": p - alpha * (p - 1), "S_empirical": p * e,
                     "digests": sorted({x["digest_sha256"] for x in rs})})
        print(f"  {variant:>14} p={p} Tp={tp:8.2f}s alpha={alpha:.5f} E={e:.3f} "
              f"S_scaled={p - alpha * (p - 1):.3f} pE={p * e:.3f} digests={len(rows[-1]['digests'])}")
    log.write({"type": "summary", "rows": rows})
