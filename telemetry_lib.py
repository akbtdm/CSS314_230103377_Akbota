import hashlib
import json
import os
import resource
import time
from typing import Any, Dict, List, Optional


def now_ns() -> int:
    return time.perf_counter_ns()


def ns_to_sec(dt_ns: int) -> float:
    return max(0.0, dt_ns / 1e9)


def get_rusage_snapshot() -> Dict[str, Any]:
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    try:
        ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    except Exception:
        ru_child = ru_self
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "self_utime_s": float(ru_self.ru_utime),
        "self_stime_s": float(ru_self.ru_stime),
        "self_maxrss_kb": int(ru_self.ru_maxrss),
        "self_nvcsw": int(ru_self.ru_nvcsw),
        "self_nivcsw": int(ru_self.ru_nivcsw),
        "child_utime_s": float(ru_child.ru_utime),
        "child_stime_s": float(ru_child.ru_stime),
        "child_maxrss_kb": int(ru_child.ru_maxrss),
        "child_nvcsw": int(ru_child.ru_nvcsw),
        "child_nivcsw": int(ru_child.ru_nivcsw),
    }


def worker_seed_hex(worker_id: int) -> str:
    try:
        user = os.getlogin()
    except Exception:
        user = os.environ.get("USER", "user")
    node = os.uname().nodename
    payload = f"{node}:{user}:{worker_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def digest_floats(values: List[float]) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(repr(float(v)).encode("utf-8"))
        h.update(b";")
    return h.hexdigest()


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
