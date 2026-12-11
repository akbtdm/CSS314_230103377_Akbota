"""Lab 1.1 - Process Identity, Oversubscription & Pinning Telemetry.

Run:  mpirun -np 6 python3 lab01_topology.py
      mpirun -np 6 --bind-to core --report-bindings python3 lab01_topology.py
      mpirun -np 6 --map-by slot --report-bindings python3 lab01_topology.py

ANALYSIS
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

CAPTURED OUTPUT (logs/lab01.txt, produced by ./run_all.sh)
    $ mpirun -np 6 python3 lab01_topology.py
    === Lab 1.1 topology ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=6 MPI=Open MPI v5.0.11
    PIDs: r0=96591, r1=96592, r2=96593, r3=96594, r4=96595, r5=96596
    logical CPUs (os.cpu_count) = 10, launcher pid of rank 0's parent = 96590
    rank     pid    ppid parent   lrank processor                    affinity
    -------------------------------------------------------------------------
       0   96591   96590 prte         0 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       1   96592   96590 prte         1 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       2   96593   96590 prte         2 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       3   96594   96590 prte         3 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       4   96595   96590 prte         4 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       5   96596   96590 prte         5 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
    distinct parent PIDs: [96590] -> all ranks share one parent
    [exit code 0]

    $ mpirun -np 6 --bind-to core --report-bindings python3 lab01_topology.py
    --------------------------------------------------------------------------
    A request was made to bind a process, but at least one node does NOT
    support binding processes to cpus.

    Node: MacBook-Pro-akbota

    PRRTE uses the "hwloc" library to perform process and memory
    binding. This error message means that hwloc has indicated that
    processor binding support is not available on this machine.

    On OS X, processor and memory binding is not available at all (i.e.,
    the OS does not expose this functionality).

    On Linux, lack of the functionality can mean that you are on a
    platform where processor and memory affinity is not supported in Linux
    itself, or that hwloc was built without NUMA and/or processor affinity
    support. When building hwloc (which, depending on your PRRTE
    installation, may be embedded in PRRTE itself), it is important to
    have the libnuma header and library files available. Different linux
    distributions package these files under different names; look for
    packages with the word "numa" in them. You may also need a developer
    version of the package (e.g., with "dev" or "devel" in the name) to
    obtain the relevant header files.

    If you are getting this message on a non-OS X, non-Linux platform,
    then hwloc does not support processor / memory affinity on this
    platform. If the OS/platform does actually support processor / memory
    affinity, then you should contact the hwloc maintainers:
    https://github.com/open-mpi/hwloc.
    --------------------------------------------------------------------------
    [exit code 213]

    $ mpirun -np 6 --map-by slot --report-bindings python3 lab01_topology.py
    === Lab 1.1 topology ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=6 MPI=Open MPI v5.0.11
    PIDs: r0=96599, r1=96600, r2=96601, r3=96602, r4=96603, r5=96604
    logical CPUs (os.cpu_count) = 10, launcher pid of rank 0's parent = 96598
    rank     pid    ppid parent   lrank processor                    affinity
    -------------------------------------------------------------------------
       0   96599   96598 prte         0 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       1   96600   96598 prte         1 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       2   96601   96598 prte         2 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       3   96602   96598 prte         3 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       4   96603   96598 prte         4 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
       5   96604   96598 prte         5 MacBook-Pro-akbota.local     n/a (darwin: no sched_getaffinity, psutil has no cpu_affinity)
    distinct parent PIDs: [96598] -> all ranks share one parent
    [exit code 0]
"""
import os
import sys

import mpilab_common as common
from mpi4py import MPI

try:
    import psutil
except ImportError:  # psutil is optional, only used for names / fallback
    psutil = None


def affinity_mask():
    """CPU affinity set of this process, or an explanation why there is none."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    if psutil is not None:
        proc = psutil.Process()
        if hasattr(proc, "cpu_affinity"):
            return sorted(proc.cpu_affinity())
    return f"n/a ({sys.platform}: no sched_getaffinity, psutil has no cpu_affinity)"


def process_name(pid):
    if psutil is None:
        return "?"
    try:
        return psutil.Process(pid).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
        return f"<{type(exc).__name__}>"


def collect(comm):
    ppid = os.getppid()
    return {
        "rank": comm.Get_rank(),
        "pid": os.getpid(),
        "ppid": ppid,
        "parent": process_name(ppid),
        "proc_name": MPI.Get_processor_name(),
        "local_rank": os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "?"),
        "affinity": affinity_mask(),
    }


def main():
    comm = MPI.COMM_WORLD
    common.banner(comm, "Lab 1.1 topology")
    rows = comm.gather(collect(comm), root=0)
    if comm.Get_rank() != 0:
        return
    print(f"logical CPUs (os.cpu_count) = {os.cpu_count()}, "
          f"launcher pid of rank 0's parent = {rows[0]['ppid']}")
    head = f"{'rank':>4} {'pid':>7} {'ppid':>7} {'parent':<8} {'lrank':>5} {'processor':<28} affinity"
    print(head)
    print("-" * len(head))
    for row in sorted(rows, key=lambda r: r["rank"]):
        print(f"{row['rank']:>4} {row['pid']:>7} {row['ppid']:>7} {row['parent']:<8} "
              f"{row['local_rank']:>5} {row['proc_name']:<28} {row['affinity']}")
    ppids = {row["ppid"] for row in rows}
    print(f"distinct parent PIDs: {sorted(ppids)} -> "
          f"{'all ranks share one parent' if len(ppids) == 1 else 'multiple parents'}")


if __name__ == "__main__":
    main()
