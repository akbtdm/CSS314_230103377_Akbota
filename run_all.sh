#!/bin/bash
# Runs the four Karp-Flatt experiments in order, commits each task's raw telemetry
# right after it finishes, then captures verify_lab.py into RESULTS.txt.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"

run_task() {
  local n="$1" script="$2" label="$3"
  echo "=== $(date '+%F %T') task$n start: $script"
  "$PY" -u "$script" 2>&1 | tee "logs/task$n.console.txt"
  git add "logs/task$n.jsonl" "logs/task$n.console.txt"
  git commit -q -m "data: task$n $label telemetry"
  echo "=== $(date '+%F %T') task$n committed"
}

run_task 1 task1_gil.py "GIL threads vs processes"
run_task 2 task2_ipc.py "Pool.map IPC stencil"
run_task 3 task3_shm.py "SharedMemory barrier stencil"
run_task 4 task4_granularity.py "chunk granularity"

"$PY" verify_lab.py | tee RESULTS.txt
git add RESULTS.txt
git commit -q -m "docs: RESULTS.txt captured from verify_lab.py"
echo "=== $(date '+%F %T') all done"
