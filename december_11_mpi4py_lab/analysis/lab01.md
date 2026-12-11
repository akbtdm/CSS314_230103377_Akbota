Parent PIDs: all 6 ranks report the same PPID, and that process is `prte`, not
my shell and not `mpirun`/`prterun` itself. Open MPI 5 runs every local job
through a PRRTE daemon (prted/prte). The daemon fork()s and exec()s each rank,
so all ranks on one node are siblings with a common parent. On a cluster
there would be one daemon per node, so the PPID would be the same within a
node and different between nodes. OMPI_COMM_WORLD_LOCAL_RANK 0..5 confirms
that the 6 ranks share a single node (MacBook-Pro-akbota.local, the same
processor name for everyone).

Oversubscription: os.cpu_count() = 10 (Apple M4: 4 performance + 6
efficiency cores, no SMT), so -np 6 does NOT need --oversubscribe here.

Affinity, run 1 (default): macOS has no os.sched_getaffinity, and
psutil.Process has no cpu_affinity on Darwin. The XNU kernel exposes no API
to pin a thread to a CPU (only advisory "affinity tags" and QoS classes), so
the affinity set is reported as n/a.

Affinity, run 2 (--bind-to core): PRRTE refuses to start the job
(exit code 213) with the hwloc message "On OS X, processor and memory binding
is not available at all". As the workbook allows, I then ran --map-by slot
--report-bindings. It starts normally, but --report-bindings prints nothing:
mapping only decides placement (all slots on this one node), and no binding
is applied.

Comparison: on Linux, the default run would show each rank's mask as a whole
package/NUMA domain (Open MPI binds to core by default only when np <= 2, and
to package/NUMA for larger jobs), so on a one-socket box every rank would show
all cores. With --bind-to core each mask would collapse to one core id
({0}, {1}, ...). On this M4 both runs end the same way: the scheduler is free
to migrate ranks between P- and E-cores at any time. This is also why later
timings on this machine (labs 04, 14) are noisier than on a pinned Linux
node.
