#!/bin/bash
# Runs every lab exactly as the workbook specifies and stores the logs in logs/.
set -u
cd "$(dirname "$0")"
mkdir -p logs
run() {  # run <log> <cmd...>
  local log="logs/$1"; shift
  echo "\$ $*" >> "$log"
  "$@" >> "$log" 2>&1
  echo "[exit code $?]" >> "$log"
  echo >> "$log"
}
{ echo "# run_all.sh started $(date '+%Y-%m-%d %H:%M:%S')"; uname -a; mpirun --version | head -1;
  python3 -c "import mpi4py, numpy, sys; print('python', sys.version.split()[0], 'mpi4py', mpi4py.__version__, 'numpy', numpy.__version__)";
  sysctl -n machdep.cpu.brand_string hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu; } > logs/environment.txt
rm -f logs/lab*.txt
run lab01.txt mpirun -np 6 python3 lab01_topology.py
run lab01.txt mpirun -np 6 --bind-to core --report-bindings python3 lab01_topology.py
run lab01.txt mpirun -np 6 --map-by slot --report-bindings python3 lab01_topology.py
run lab02.txt python3 lab02_eager_probe.py
run lab03.txt mpirun -np 4 python3 lab03_buffer_bench.py
run lab04.txt mpirun -np 8 python3 lab04_ring_overlap.py
run lab05.txt mpirun -np 5 python3 lab05_tag_forensics.py
run lab06.txt python3 lab06_scatterv_repair.py
run lab07.txt python3 lab07_collective_sync.py
run lab08.txt mpirun -np 6 python3 lab08_custom_op.py
run lab09.txt mpirun -np 8 python3 lab09_mc_integral.py
run lab10.txt mpirun -np 6 python3 lab10_stencil_2d.py
run lab10.txt mpirun -np 9 --oversubscribe python3 lab10_stencil_2d.py
run lab11.txt mpirun -np 2 python3 lab11_derived_vector.py
run lab12.txt mpirun -np 8 python3 lab12_comm_split.py
run lab13.txt mpirun -np 4 python3 lab13_mpi_io.py
run lab14.txt mpirun -np 6 python3 lab14_dynamic_pool.py
for f in logs/lab*.txt; do LC_ALL=C tr -d '\000' < "$f" > "$f.tmp" && mv "$f.tmp" "$f"; done  # prte emits a NUL byte
echo "# run_all.sh finished $(date '+%Y-%m-%d %H:%M:%S')" >> logs/environment.txt
grep -h "exit code" logs/lab*.txt | sort | uniq -c
