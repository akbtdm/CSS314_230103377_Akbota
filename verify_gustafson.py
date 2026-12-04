"""verify_gustafson.py - hash auditor, 95-minute runtime gate and ASCII table printer.

Independent of the task code: it re-reads the raw JSONL telemetry and recomputes
every aggregate from the per-trial fields. Exit code 0 only if every hard check
passes.   Usage:  python3 verify_gustafson.py | tee RESULTS.txt
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys

TASKS = (("task1", "task1.jsonl"), ("task2", "task2.jsonl"), ("task3", "task3.jsonl"), ("task4", "task4.jsonl"))
TRIAL_KEYS = ("parent_pid", "worker_pids", "t0_ns", "t_end_ns", "T_setup_s", "T_parallel_s", "T_reduce_s",
              "T_p_s", "digest_sha256", "workers", "rusage_parent_delta", "rusage_children_delta",
              "alpha_p", "E_weak", "S_scaled", "p", "W_ratio", "ts_unix", "variant", "trial")
WORKER_RUSAGE = ("ru_utime", "ru_stime", "ru_maxrss", "ru_nvcsw", "ru_nivcsw")
T1_TARGETS = {"task1": (180.0, 210.0), "task2": 150.0, "task3": 150.0, "task4": 160.0}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Audit:
    def __init__(self):
        self.failures, self.warnings = 0, 0

    def check(self, ok, label, hard=True):
        tag = "PASS" if ok else ("FAIL" if hard else "WARN")
        if not ok:
            if hard:
                self.failures += 1
            else:
                self.warnings += 1
        print(f"  [{tag}] {label}")
        return ok


def load(path):
    records = []
    with open(path, encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{no}: invalid JSON ({exc})")
    return records


def trial_problems(t):
    problems = [k for k in TRIAL_KEYS if k not in t]
    if problems:
        return [f"missing {problems}"]
    if len(t["worker_pids"]) != t["p"] or len(set(t["worker_pids"])) != t["p"]:
        problems.append("worker_pids != p distinct PIDs")
    if len(t["workers"]) != t["p"]:
        problems.append("workers != p")
    for w in t["workers"]:
        if "pid" not in w or any(k not in w.get("rusage", {}) for k in WORKER_RUSAGE):
            problems.append("worker without pid/rusage")
            break
    if not HEX64.match(t["digest_sha256"]):
        problems.append("digest not SHA-256 hex")
    phases = t["T_setup_s"] + t["T_parallel_s"] + t["T_reduce_s"]
    if abs(phases - t["T_p_s"]) > 1e-3 + 1e-6 * t["T_p_s"]:
        problems.append("phases do not sum to T_p")
    if abs((t["t_end_ns"] - t["t0_ns"]) / 1e9 - t["T_p_s"]) > 1e-6:
        problems.append("perf_counter_ns stamps disagree with T_p")
    return problems


def audit_files(audit, log_dir):
    data = {}
    print("1. Telemetry files")
    for task, name in TASKS:
        path = os.path.join(log_dir, name)
        if not audit.check(os.path.exists(path), f"{path} exists"):
            continue
        recs = load(path)
        trials = [r for r in recs if r.get("type") == "trial"]
        bad = [(t.get("variant"), t.get("p"), trial_problems(t)) for t in trials]
        bad = [b for b in bad if b[2]]
        audit.check(any(r.get("type") == "run_start" for r in recs), f"{task}: run_start record with host info")
        audit.check(any(r.get("type") == "calibration" for r in recs), f"{task}: calibration record")
        audit.check(trials and not bad, f"{task}: {len(trials)} trial records carry PIDs, perf_counter_ns, "
                                        f"phases, per-worker getrusage, SHA-256" + (f" -> {bad[:3]}" if bad else ""))
        data[task] = {"records": recs, "trials": trials}
    return data


def audit_digests(audit, data):
    print("2. Determinism / hash consistency")
    for task in ("task1", "task2", "task3"):
        groups = {}
        for t in data.get(task, {}).get("trials", []):
            groups.setdefault(t["p"], set()).add(t["digest_sha256"])
        ok = groups and all(len(d) == 1 for d in groups.values())
        audit.check(ok, f"{task}: repeated trials give identical SHA-256 for every p "
                        f"({ {p: sorted(d)[0][:12] for p, d in sorted(groups.items())} })")
    by_p = {}
    for t in data.get("task4", {}).get("trials", []):
        by_p.setdefault(t["p"], {})[t["variant"]] = t["digest_sha256"]
    for p, d in sorted(by_p.items()):
        audit.check(len(d) == 2 and len(set(d.values())) == 1,
                    f"task4 p={p}: IPC digest == SharedMemory digest ({', '.join(f'{k}={v[:12]}' for k, v in sorted(d.items()))})")
    audit.check(len(by_p) == 4, "task4: both variants present for p in {1,2,4,8}")


def audit_runtime(audit, data, min_total):
    print("3. Runtime gate and chronology")
    trials = [t for task in data.values() for t in task["trials"]]
    total = sum(t["T_p_s"] for t in trials)
    audit.check(total >= min_total, f"cumulative recorded trial time {total:.1f} s "
                                    f"({total / 60:.1f} min) >= {min_total:.0f} s")
    stamps = [r["ts_unix"] for task, _ in TASKS for r in data.get(task, {}).get("records", [])]
    audit.check(stamps == sorted(stamps), "record timestamps strictly follow task order 1 -> 4")
    if stamps:
        span = stamps[-1] - stamps[0]
        print(f"  [INFO] wall-clock span of telemetry: {span:.0f} s ({span / 60:.1f} min)")
    for task, target in T1_TARGETS.items():
        t1 = [t["T_p_s"] for t in data.get(task, {}).get("trials", []) if t["p"] == 1]
        if not t1:
            continue
        if isinstance(target, tuple):
            audit.check(all(target[0] <= x <= target[1] for x in t1),
                        f"{task}: every T1(W1) in [{target[0]:.0f}, {target[1]:.0f}] s -> "
                        f"{', '.join(f'{x:.1f}' for x in t1)}", hard=False)
        else:
            print(f"  [INFO] {task}: T1(W1) = {', '.join(f'{x:.1f}' for x in t1)} s (target ~{target:.0f} s)")


def print_table(data):
    print("4. Weak-scaling summary (means over trials; E_weak = mean T1 / mean Tp)")
    head = (f"{'task':<6}{'variant':<19}{'p':>2}{'W(p)/W1':>9}{'Tp [s]':>9}{'Tsetup':>8}{'Treduce':>9}"
            f"{'alpha_p':>9}{'E_weak':>8}{'S_scaled':>9}{'p*E':>7}{'wkr max/min':>12}")
    print(head)
    print("-" * len(head))
    for task, _ in TASKS:
        groups = {}
        for t in data.get(task, {}).get("trials", []):
            groups.setdefault((t["variant"], t["p"]), []).append(t)
        t1 = {v: statistics.mean(x["T_p_s"] for x in rs) for (v, p), rs in groups.items() if p == 1}
        for (variant, p), rs in sorted(groups.items()):
            tp = statistics.mean(x["T_p_s"] for x in rs)
            alpha = statistics.mean(x["alpha_p"] for x in rs)
            e = t1[variant] / tp
            spread = _worker_spread(rs)
            print(f"{task:<6}{variant:<19}{p:>2}{rs[0]['W_ratio']:>9.4f}{tp:>9.2f}"
                  f"{statistics.mean(x['T_setup_s'] for x in rs):>8.3f}{statistics.mean(x['T_reduce_s'] for x in rs):>9.3f}"
                  f"{alpha:>9.5f}{e:>8.3f}{p - alpha * (p - 1):>9.3f}{p * e:>7.2f}{spread:>12}")
        print("-" * len(head))


def _worker_spread(rs):
    ratios = []
    for t in rs:
        times = [w.get("compute_s") or (w["t_end_ns"] - w["t_start_ns"]) / 1e9 for w in t["workers"]]
        ratios.append(max(times) / min(times))
    return f"{statistics.mean(ratios):.2f}x"


def print_diagnostics(data):
    print("5. Task-specific diagnostics (from raw telemetry)")
    for t in data.get("task1", {}).get("trials", []):
        if t["trial"] == 1:
            r = t["result"]
            print(f"  task1 p={t['p']}: estimate={r['estimate']:.6f} exact={r['exact']:.6f} "
                  f"|err|={r['abs_error']:.2e} stderr={r['std_error']:.2e}")
    for t in data.get("task2", {}).get("trials", []):
        rss = max(w["rusage"]["ru_maxrss"] for w in t["workers"])
        print(f"  task2 rep={t['trial']} p={t['p']}: footprint={t['result']['total_footprint_bytes'] / 2**30:.2f} GiB "
              f"aggregate={t['aggregate_eff_GBps']:.1f} GB/s per-worker peak RSS={rss / 2**20:.0f} MiB")
    for t in data.get("task3", {}).get("trials", []):
        r = t["result"]
        print(f"  task3 rep={t['trial']} p={t['p']}: records={r['records_in']} collisions={r['collision_groups']} "
              f"Treduce={t['T_reduce_s']:.2f}s alpha={t['alpha_p']:.4f}")
    for t in data.get("task4", {}).get("trials", []):
        print(f"  task4 {t['variant']:<13} p={t['p']} N={t['N_p']}: comm/sync={t['T_comm_s']:.3f}s "
              f"serial-in-loop={t['T_serial_inloop_s']:.3f}s pickled={t['bytes_pickled_out'] / 2**20:.1f} MiB "
              f"momentum={max(abs(x) for x in t['result']['final_momentum']):.2e}")


def print_git(audit, min_commits):
    print("6. Git commit trail")
    try:
        out = subprocess.run(["git", "log", "--reverse", "--format=%h %aI %s"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        audit.check(False, f"git log readable ({exc})", hard=False)
        return
    lines = out.splitlines()
    for line in lines:
        print(f"  {line}")
    audit.check(len(lines) >= min_commits - 1, f"{len(lines)} commits so far (+1 for RESULTS.txt -> >= {min_commits})",
                hard=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--min-total-s", type=float, default=5700.0)
    ap.add_argument("--min-commits", type=int, default=6)
    args = ap.parse_args()
    audit = Audit()
    print("=" * 100)
    print("GUSTAFSON WEAK-SCALING LAB - verification report")
    print("=" * 100)
    data = audit_files(audit, args.logs)
    host = next((r["host"] for t in data.values() for r in t["records"] if r.get("type") == "run_start"), {})
    print(f"  [INFO] host: {host.get('cpu_brand')} | {host.get('perf_cores')}P+{host.get('eff_cores')}E cores | "
          f"{host.get('nodename')} | login={host.get('login')} ({host.get('login_source')}) | Python {host.get('python')}")
    audit_digests(audit, data)
    audit_runtime(audit, data, args.min_total_s)
    print_table(data)
    print_diagnostics(data)
    print_git(audit, args.min_commits)
    verdict = "PASS" if audit.failures == 0 else "FAIL"
    print("=" * 100)
    print(f"VERDICT: {verdict}  ({audit.failures} failed, {audit.warnings} warnings)")
    sys.exit(0 if audit.failures == 0 else 1)


if __name__ == "__main__":
    main()
