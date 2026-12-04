"""Shared telemetry, timing and JSONL logging for the Karp-Flatt lab (standard library only).

Every trial record carries os.getpid(), all worker PIDs (and thread ids for thread
runs), time.perf_counter_ns() and time.process_time_ns() stamps, voluntary /
involuntary context switches from resource.getrusage(resource.RUSAGE_SELF) of the
parent and of every worker, and a SHA-256 digest of the computed output.

Karp-Flatt experimentally determined serial fraction (p > 1):
    e(p) = (1/S(p) - 1/p) / (1 - 1/p) = (p*Tp - T1) / (T1*(p - 1))
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import pwd
import resource
import statistics
import subprocess
import sys
import threading
import time

BARRIER_TIMEOUT_S = 300
WAIT_TIMEOUT_S = 7200
RUSAGE_FIELDS = ("ru_utime", "ru_stime", "ru_maxrss", "ru_nvcsw", "ru_nivcsw")
MAXRSS_UNIT = "bytes" if sys.platform == "darwin" else "kilobytes"


def now_ns():
    return time.perf_counter_ns()


def ns_to_s(ns):
    return ns / 1e9


# ---------------------------------------------------------------- identity
def machine_login():
    """os.getlogin() as the handout asks; when the process has no login session
    (getlogin() fails or reports 'root' for a non-root uid) use the uid owner."""
    try:
        raw = os.getlogin()
    except OSError:
        raw = None
    if raw and not (raw == "root" and os.getuid() != 0):
        return raw, raw, "os.getlogin()"
    return pwd.getpwuid(os.getuid()).pw_name, raw, "pwd.getpwuid(os.getuid())"


def machine_seed_hex():
    return hashlib.sha256(f"{os.uname().nodename}:{machine_login()[0]}".encode()).hexdigest()


def _sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"
    return out.stdout.strip() or None


def host_info():
    login, raw, source = machine_login()
    return {
        "nodename": os.uname().nodename, "login": login, "getlogin_raw": raw, "login_source": source,
        "seed_sha256": machine_seed_hex(), "platform": platform.platform(), "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(), "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "perf_cores": _sysctl("hw.perflevel0.physicalcpu"), "eff_cores": _sysctl("hw.perflevel1.physicalcpu"),
        "physical_cores": _sysctl("hw.physicalcpu"), "cacheline_bytes": _sysctl("hw.cachelinesize"),
        "l2_perf_bytes": _sysctl("hw.perflevel0.l2cachesize"), "memsize_bytes": _sysctl("hw.memsize"),
        "mp_start_method": "spawn", "ru_maxrss_unit": MAXRSS_UNIT,
    }


def perf_core_count():
    value = _sysctl("hw.perflevel0.physicalcpu")
    return int(value) if value and value.isdigit() else os.cpu_count()


# ---------------------------------------------------------------- telemetry
def rusage(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {f: getattr(r, f) for f in RUSAGE_FIELDS}


def snapshot():
    return {"perf_counter_ns": time.perf_counter_ns(), "process_time_ns": time.process_time_ns(),
            "rusage_self": rusage(), "rusage_children": rusage(resource.RUSAGE_CHILDREN)}


def snapshot_delta(a, b):
    out = {"perf_counter_ns": b["perf_counter_ns"] - a["perf_counter_ns"],
           "process_time_ns": b["process_time_ns"] - a["process_time_ns"]}
    for who in ("rusage_self", "rusage_children"):
        d = {f: b[who][f] - a[who][f] for f in RUSAGE_FIELDS if f != "ru_maxrss"}
        d["ru_maxrss_lifetime"] = b[who]["ru_maxrss"]
        out[who] = d
    return out


def worker_start():
    return {"perf": time.perf_counter_ns(), "cpu": time.process_time_ns(), "thread_cpu": time.thread_time_ns()}


def worker_stamp(start, extra):
    """What every worker (process or thread) reports about itself."""
    return {
        "pid": os.getpid(), "ppid": os.getppid(), "thread_native_id": threading.get_native_id(),
        "perf_start_ns": start["perf"], "perf_end_ns": time.perf_counter_ns(),
        "process_time_ns": time.process_time_ns() - start["cpu"],
        "thread_time_ns": time.thread_time_ns() - start["thread_cpu"],
        "rusage_self": rusage(), **extra,
    }


_REPORT_BARRIER = None


def pool_worker_init(barrier, pid_queue, report_barrier=None):
    global _REPORT_BARRIER
    _REPORT_BARRIER = report_barrier
    pid_queue.put(os.getpid())
    barrier.wait(BARRIER_TIMEOUT_S)


def report_rusage(_):
    """Map p of these onto a Pool after the timed phase: the Barrier(p) forces one per worker."""
    _REPORT_BARRIER.wait(BARRIER_TIMEOUT_S)
    return {"pid": os.getpid(), "process_time_ns": time.process_time_ns(), "rusage_self": rusage()}


def karp_flatt(p, t1, tp):
    s = t1 / tp
    e = s / p
    kf = (p * tp - t1) / (t1 * (p - 1)) if p > 1 else None
    return {"T1_s": t1, "S_p": s, "E_p": e, "e_karp_flatt": kf}


def sha256_parts(parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()


def phases(t0, t1, t2, t3):
    return {"perf_t0_ns": t0, "perf_setup_end_ns": t1, "perf_parallel_end_ns": t2, "perf_end_ns": t3,
            "T_setup_s": ns_to_s(t1 - t0), "T_parallel_s": ns_to_s(t2 - t1),
            "T_reduce_s": ns_to_s(t3 - t2), "T_p_s": ns_to_s(t3 - t0)}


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
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(stamped, sort_keys=True, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return stamped


def start_log(path, task, params):
    log = JsonlLog(path, task)
    log.write({"type": "run_start", "parent_pid": os.getpid(), "host": host_info(), "params": params})
    return log


def base_parser(description, log, trials, target_s):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--log", default=log)
    ap.add_argument("--trials", type=int, default=trials)
    ap.add_argument("--target-s", type=float, default=target_s, help="calibration target for T1")
    ap.add_argument("--w", type=int, default=0, help="skip calibration and use this workload size")
    ap.add_argument("--ps", default="2,4,8")
    return ap


def parse_ps(text):
    ps = tuple(int(x) for x in text.split(","))
    if any(p < 2 or p > 64 for p in ps):
        raise SystemExit("--ps must list worker counts >= 2")
    return ps


def finish_trial(log, base, measured, t1):
    rec = {"type": "trial", **base, **measured, **karp_flatt(base["p"], t1, measured["T_p_s"])}
    stamped = log.write(rec)
    print(fmt_trial(stamped), flush=True)
    return stamped


def fmt_trial(r):
    kf = r["e_karp_flatt"]
    kf_txt = "   -   " if kf is None else f"{kf:+.4f}"
    return (f"[{r['task']}] {r['variant']:<22} rep={r['trial']} p={r['p']} Tp={r['T_p_s']:8.2f}s "
            f"T1={r['T1_s']:8.2f}s S={r['S_p']:.3f} E={r['E_p']:.3f} e={kf_txt} sha={r['digest_sha256'][:12]}")


def print_summary(records):
    groups = {}
    for r in records:
        groups.setdefault((r["variant"], r["p"]), []).append(r)
    print("  summary (means over repetitions):")
    for (variant, p), rs in sorted(groups.items()):
        tp = statistics.mean(r["T_p_s"] for r in rs)
        t1 = statistics.mean(r["T1_s"] for r in rs)
        kf = karp_flatt(p, t1, tp)
        e_txt = "-" if kf["e_karp_flatt"] is None else f"{kf['e_karp_flatt']:+.4f}"
        print(f"    {variant:<22} p={p} T1={t1:8.2f} Tp={tp:8.2f} S={kf['S_p']:.3f} E={kf['E_p']:.3f} e={e_txt} "
              f"digests={len({r['digest_sha256'] for r in rs})}")
