#!/bin/bash
# Runs the four experiments in order and commits each task's raw telemetry
# right after that task finishes, then captures verify_gustafson.py into RESULTS.txt.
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

run_task 1 task1_mc.py "Monte Carlo weak-scaling"
run_task 2 task2_membw.py "memory-bandwidth"
run_task 3 task3_serial_dom.py "serial-aggregation"
run_task 4 task4_nbody_weak.py "N-body IPC vs SharedMemory"

"$PY" verify_gustafson.py | tee RESULTS.txt
git add RESULTS.txt
git commit -q -m "docs: RESULTS.txt captured from verify_gustafson.py"
echo "=== $(date '+%F %T') all done"
