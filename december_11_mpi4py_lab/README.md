# MPI Parallel Computing Lab Workbook (mpi4py) — 230103377

Instructor: Sufyan bin Uzayr. Machine: Apple M4 (4P + 6E cores), macOS 15,
Open MPI 5.0.11 (Homebrew), mpi4py 4.1.2, Python 3.13.5, NumPy 2.1.3.
Machine seed `S = 2968571781` (`akbota@MacBook-Pro-akbota.local`, workbook rule).

Every script prints user, host, S and rank PIDs. Each `labNN_*.py` docstring holds
the analysis and the verbatim terminal output of the run (`logs/labNN.txt`).

| Script | Topic | Key measured result |
|---|---|---|
| lab01_topology.py | PIDs, PPID, affinity | all ranks are children of one `prte` daemon; macOS has no affinity API, `--bind-to core` refused by hwloc |
| lab02_eager_probe.py | eager limit / deadlock | 4016 B completes, 4024 B deadlocks (sm `eager_limit` 4096 incl. header); Sendrecv fix, SHA-256 verified 128 B–8 MiB |
| lab03_buffer_bench.py | pickle vs buffer | 128 MiB: bcast 59.8 ms vs Bcast 10.4 ms (5.8x); `M[:, ::2]` → BufferError |
| lab04_ring_overlap.py | Isend/Irecv ring | serialized 64.4 ms, overlapped 61.3 ms, overlapped+Testall 58.8 ms per ring trip |
| lab05_tag_forensics.py | wildcard tags | phase 2 overtook phase 1 in 10/20 trials; probe-per-phase fix 20/20 |
| lab06_scatterv_repair.py | Scatterv/Gatherv | 3 bugs reproduced (loss, truncate+hang, int64-as-double); exact match on -np 3, 5, 7 |
| lab07_collective_sync.py | collective divergence | rank 2 leaves at it=2 → others hang in allreduce #2; LOR stops all at it=2 (res 0.036944) |
| lab08_custom_op.py | custom MPI.Op top-12 | Reduce == central sort of 300 000 values; op/datatype freed |
| lab09_mc_integral.py | MC 5D integral | I = 0.19765720, 99% CI [0.19757021, 0.19774420]; Gauss-Legendre 0.19766749 inside |
| lab10_stencil_2d.py | Cartesian halo stencil | torus neighbours verified; relative mass drift 1.4e-14 after 250 steps (-np 6 and 9) |
| lab11_derived_vector.py | Create_vector | column 781 sent zero-copy in one Send, bit-identical |
| lab12_comm_split.py | Split / intercomm | Exscan verified; inter-group checksum 39f1b1ff16e5e053 == flat Allreduce |
| lab13_mpi_io.py | MPI-IO Write_all | 800 000-byte file layout verified, file deleted |
| lab14_dynamic_pool.py | master–worker pool | 64 tasks, speedup 3.0x on 5 workers, busy max/mean 1.29 |

Reproduce everything (≈1 minute):

```bash
brew install open-mpi && python3 -m pip install mpi4py
./run_all.sh            # writes logs/
python3 embed_outputs.py  # copies analysis/ + logs/ into the docstrings
```

labs 02, 06 and 07 are drivers: run them with plain `python3`, they start
`mpirun` themselves so that deadlocking/hanging variants can be killed by a watchdog.
