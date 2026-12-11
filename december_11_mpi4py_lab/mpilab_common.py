"""Shared helpers for the MPI lab workbook (mpi4py).

Import this module FIRST in every lab script: it pins BLAS to one thread per
MPI rank before NumPy is loaded, so ranks do not oversubscribe the cores.
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

from mpi4py import MPI  # noqa: E402

from machine_seed import HOST, S, USER, sha256_of  # noqa: E402,F401


def banner(comm, title):
    """Print user, host, S and every rank's PID (collective on comm)."""
    rank = comm.Get_rank()
    pids = comm.gather((rank, os.getpid()), root=0)
    if rank == 0:
        print(f"=== {title} ===")
        print(f"user={USER} host={HOST} S={S} ranks={comm.Get_size()} "
              f"MPI={MPI.Get_library_version().split(',')[0]}")
        print("PIDs: " + ", ".join(f"r{r}={p}" for r, p in sorted(pids)))
    comm.Barrier()
    return pids

