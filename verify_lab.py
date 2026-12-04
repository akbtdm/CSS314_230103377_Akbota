"""verify_lab.py - hash verifier, runtime auditor and ASCII Karp-Flatt table generator.

Independent of the task code: it re-reads the raw JSONL telemetry and recomputes every
aggregate. Exit code 0 only if all hard checks pass.
Usage:  python3 verify_lab.py | tee RESULTS.txt
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys

TASKS = ("task1", "task2", "task3", "task4")
TRIAL_KEYS = ("parent_pid", "worker_pids", "perf_t0_ns", "perf_end_ns", "T_setup_s", "T_parallel_s",
              "T_reduce_s", "T_p_s", "parent_delta", "workers", "digest_sha256", "T1_s", "S_p", "E_p",
              "e_karp_flatt", "p", "variant", "trial", "ts_unix")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Audit:
    def __init__(self):
        self.failures = self.warnings = 0

    def check(self, ok, label, hard=True):
        if not ok:
            self.failures += hard
            self.warnings += not hard
        print(f"  [{'PASS' if ok else ('FAIL' if hard else 'WARN')}] {label}")
        return ok


def load(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{no}: invalid JSON ({exc})")
    return out


def trial_problems(t):
    missing = [k for k in TRIAL_KEYS if k not in t]
    if missing:
        return [f"missing {missing}"]
    problems = []
    pd = t["parent_delta"]
    if "process_time_ns" not in pd or any(k not in pd["rusage_self"] for k in ("ru_nvcsw", "ru_nivcsw")):
        problems.append("parent process_time_ns / context switches missing")
    if len(t["worker_pids"]) != t["p"]:
        problems.append("worker_pids != p")
    if t["variant"] == "threads":
        if len(set(t.get("worker_thread_ids", []))) != t["p"]:
            problems.append("thread run without p distinct thread ids")
    elif len(set(t["worker_pids"])) != t["p"]:
        problems.append("worker_pids not distinct")
    for w in t["workers"]:
        if "pid" not in w or any(k not in w.get("rusage_self", {}) for k in ("ru_nvcsw", "ru_nivcsw")):
            problems.append("worker without pid / getrusage context switches")
            break
    if not HEX64.match(t["digest_sha256"]):
        problems.append("digest is not SHA-256 hex")
    if abs(t["T_setup_s"] + t["T_parallel_s"] + t["T_reduce_s"] - t["T_p_s"]) > 1e-3:
        problems.append("phases do not sum to T_p")
    if abs((t["perf_end_ns"] - t["perf_t0_ns"]) / 1e9 - t["T_p_s"]) > 1e-6:
        problems.append("perf_counter_ns stamps disagree with T_p")
    return problems


def audit_files(audit, log_dir):
    print("1. Telemetry files")
    data = {}
    for task in TASKS:
        path = os.path.join(log_dir, f"{task}.jsonl")
        if not audit.check(os.path.exists(path), f"{path} exists"):
            continue
        recs = load(path)
        trials = [r for r in recs if r.get("type") == "trial"]
        bad = [(t.get("variant"), t.get("p"), trial_problems(t)) for t in trials]
        bad = [b for b in bad if b[2]]
        audit.check(any(r.get("type") == "run_start" for r in recs), f"{task}: run_start record (host, seed)")
        audit.check(bool(trials) and not bad, f"{task}: {len(trials)} trials carry getpid, worker PIDs, "
                    f"perf_counter_ns, process_time_ns, nvcsw/nivcsw, SHA-256" + (f" -> {bad[:3]}" if bad else ""))
        data[task] = {"records": recs, "trials": trials}
    return data


def audit_hashes(audit, data):
    print("2. Output hashes vs p = 1 baseline")
    for task in TASKS:
        trials = [t for t in data.get(task, {}).get("trials", []) if not t.get("calibration")]
        base = {t["digest_sha256"] for t in trials if t["p"] == 1}
        others = {t["digest_sha256"] for t in trials if t["p"] > 1}
        ok = len(base) == 1 and others <= base
        audit.check(ok, f"{task}: {len(trials)} runs, every multi-worker hash == p=1 hash "
                        f"({next(iter(base))[:16] if len(base) == 1 else sorted(base)})")
    t2 = {t["digest_sha256"] for t in data.get("task2", {}).get("trials", [])}
    t3 = {t["digest_sha256"] for t in data.get("task3", {}).get("trials", [])}
    audit.check(bool(t2) and t2 == t3, "task3 SharedMemory grid hash == task2 Pool.map grid hash (bit for bit)")


def audit_runtime(audit, data, min_total):
    print("3. Runtime audit")
    trials = [t for d in data.values() for t in d["trials"]]
    total = sum(t["T_p_s"] for t in trials)
    audit.check(total >= min_total, f"total recorded wall-clock over {len(trials)} trials = {total:.1f} s "
                                    f"({total / 60:.1f} min) >= {min_total:.0f} s")
    stamps = [r["ts_unix"] for task in TASKS for r in data.get(task, {}).get("records", [])]
    audit.check(stamps == sorted(stamps), "records are chronological across task1 -> task4")
    if stamps:
        print(f"  [INFO] telemetry wall-clock span {stamps[-1] - stamps[0]:.0f} s ({(stamps[-1] - stamps[0]) / 60:.1f} min)")
    full = [t["T_p_s"] for t in data.get("task1", {}).get("trials", []) if t.get("calibration")]
    if full:
        audit.check(720 <= full[-1] <= 900, f"task1 calibrated T1(N) = {full[-1]:.1f} s in [720, 900]", hard=False)
    for task, target in (("task2", 300), ("task3", None), ("task4", 240)):
        t1 = [t["T_p_s"] for t in data.get(task, {}).get("trials", []) if t["p"] == 1]
        if t1:
            note = f" (target ~{target} s)" if target else ""
            print(f"  [INFO] {task} T1 = {', '.join(f'{x:.1f}' for x in t1)} s{note}")


def print_table(data):
    print("4. Karp-Flatt summary (means over repetitions; S = T1/Tp, E = S/p, e = (p*Tp - T1)/(T1*(p-1)))")
    head = f"{'task':<6}{'variant':<16}{'p':>3}{'T1 [s]':>10}{'Tp [s]':>10}{'S(p)':>8}{'E(p)':>8}{'e(p)':>10}{'runs':>6}"
    print(head)
    print("-" * len(head))
    for task in TASKS:
        groups = {}
        for t in data.get(task, {}).get("trials", []):
            groups.setdefault((t["variant"], t["p"]), []).append(t)
        for (variant, p), rs in sorted(groups.items(), key=lambda kv: (kv[0][1] > 1, kv[0][0], kv[0][1])):
            t1 = statistics.mean(r["T1_s"] for r in rs)
            tp = statistics.mean(r["T_p_s"] for r in rs)
            s = t1 / tp
            e = "-" if p == 1 else f"{(p * tp - t1) / (t1 * (p - 1)):+.4f}"
            print(f"{task:<6}{variant:<16}{p:>3}{t1:>10.2f}{tp:>10.2f}{s:>8.3f}{s / p:>8.3f}{e:>10}{len(rs):>6}")
        print("-" * len(head))


def print_diagnostics(data):
    print("5. Diagnostics from raw telemetry")
    for t in data.get("task2", {}).get("trials", []):
        if t["trial"] == 1:
            print(f"  task2 p={t['p']}: comm/pickle overhead={t['T_comm_s']:.2f}s parent copy={t['T_parent_copy_s']:.2f}s "
                  f"bytes through pipes={t['bytes_moved'] / 2**30:.2f} GiB")
    for t in data.get("task3", {}).get("trials", []):
        if t["trial"] == 1:
            print(f"  task3 p={t['p']}: barrier wait mean={t['T_barrier_wait_mean_s']:.2f}s max={t['T_barrier_wait_max_s']:.2f}s "
                  f"cache lines shared at slice boundaries={t['boundary_lines_shared']} task2 match={t['task2_digest_match']}")
    for t in data.get("task4", {}).get("trials", []):
        c = t["task_cost_us"]
        print(f"  task4 {t['variant']:<14} p={t['p']} chunksize={t['chunksize']:<7} lambda={t['load_imbalance_lambda']:.3f} "
              f"task cost us: median={c['median']:.0f} p99={c['p99']:.0f} max={c['max']:.0f}")


def print_git(audit, min_commits):
    print("6. Git commit trail")
    try:
        out = subprocess.run(["git", "log", "--reverse", "--format=%h %aI %s"], capture_output=True,
                             text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        audit.check(False, f"git log readable ({exc})", hard=False)
        return
    lines = out.splitlines()
    for line in lines:
        print(f"  {line}")
    audit.check(len(lines) + 1 >= min_commits, f"{len(lines)} commits so far (+1 for RESULTS.txt, need >= {min_commits})",
                hard=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--min-total-s", type=float, default=7000.0)
    ap.add_argument("--min-commits", type=int, default=6)
    args = ap.parse_args()
    audit = Audit()
    print("=" * 96)
    print("KARP-FLATT LAB - verification report")
    print("=" * 96)
    data = audit_files(audit, args.logs)
    host = next((r["host"] for d in data.values() for r in d["records"] if r.get("type") == "run_start"), {})
    print(f"  [INFO] host: {host.get('cpu_brand')} | {host.get('perf_cores')}P+{host.get('eff_cores')}E | "
          f"{host.get('nodename')} | login={host.get('login')} ({host.get('login_source')}) | seed={str(host.get('seed_sha256'))[:16]}")
    audit_hashes(audit, data)
    audit_runtime(audit, data, args.min_total_s)
    print_table(data)
    print_diagnostics(data)
    print_git(audit, args.min_commits)
    print("=" * 96)
    print(f"VERDICT: {'PASS' if audit.failures == 0 else 'FAIL'}  ({audit.failures} failed, {audit.warnings} warnings)")
    sys.exit(0 if audit.failures == 0 else 1)


if __name__ == "__main__":
    main()
