"""Lab 1.3 - Pickle Serialization Overhead vs. Direct Buffer Protocol.

Run:  mpirun -np 4 python3 lab03_buffer_bench.py

ANALYSIS
    Timing table: see captured output (15 timed iterations after 2 warm-ups;
    each sample is the slowest rank, taken with allreduce MAX of MPI.Wtime
    deltas). The buffer-protocol `comm.Bcast` moves the 128 MiB matrix at about
    12 GiB/s. Pickle-based `comm.bcast` is about 6x slower. It serializes the
    whole object into a new bytes object on the root, sends that (plus a size
    message), and every receiver un-pickles it into a newly allocated 128 MiB
    array. That is two extra full-size memory copies and allocations per
    broadcast, on top of the transfer. Uppercase Bcast hands MPI the raw data
    pointer of an array that already exists, with count = 16,777,216 and type
    DOUBLE, so the only cost left is the transfer itself.

    Memory layout: `M[:, ::2]` is a view with strides (32768, 16). Rows are still
    32 KiB apart, but inside a row only every other double is used, so the
    selected elements do not form one contiguous block. MPI's buffer model
    (address, count, datatype) can only describe a contiguous run of a basic
    type. mpi4py checks the buffer export (via buffer protocol / DLPack) and
    raises `BufferError: dlpack: buffer is not contiguous` on every rank before
    any MPI call is made, so nothing hangs and no wrong data is sent.
    `np.ascontiguousarray` makes a packed copy (strides (16384, 8), 64 MiB extra)
    that broadcasts correctly. Lab 4.1 shows how to avoid that copy with an MPI
    derived datatype.

CAPTURED OUTPUT (logs/lab03.txt, produced by ./run_all.sh)
    $ mpirun -np 4 python3 lab03_buffer_bench.py
    === Lab 1.3 pickle vs buffer broadcast ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=4 MPI=Open MPI v5.0.11
    PIDs: r0=96705, r1=96706, r2=96707, r3=96708
    matrix (4096, 4096) float64 = 128 MiB, 2 warmup + 15 timed, time = slowest rank per iteration (MPI.Wtime)
    method                     mean ms    median       min       max     std   GiB/s  sha ok
    comm.bcast (pickle)          59.80     58.51     57.87     76.33    4.47    2.09  True
    comm.Bcast (buffer)          10.36     10.15      9.64     11.35    0.62   12.06  True
    speedup Bcast vs bcast (mean): 5.77x

    Non-contiguous slice M[:, ::2]:
      shape=(4096, 2048) strides=(32768, 16) C_CONTIGUOUS=False owns_data=False
      rank 0: comm.Bcast(M[:, ::2]) REJECTED -> BufferError: dlpack: buffer is not contiguous
      rank 1: comm.Bcast(M[:, ::2]) REJECTED -> BufferError: dlpack: buffer is not contiguous
      rank 2: comm.Bcast(M[:, ::2]) REJECTED -> BufferError: dlpack: buffer is not contiguous
      rank 3: comm.Bcast(M[:, ::2]) REJECTED -> BufferError: dlpack: buffer is not contiguous
      with np.ascontiguousarray: shape=(4096, 2048) strides=(16384, 8) copy=64 MiB, all ranks equal to M[:, ::2]: True
    [exit code 0]
"""
import mpilab_common as common
import numpy as np
from mpi4py import MPI

SHAPE = (4096, 4096)
WARMUP, ITERS = 2, 15


def time_bcast(comm, fn):
    """Time ITERS broadcasts after WARMUP; return list of max-over-ranks seconds."""
    samples = []
    for it in range(WARMUP + ITERS):
        comm.Barrier()
        t0 = MPI.Wtime()
        fn()
        dt = MPI.Wtime() - t0
        slowest = comm.allreduce(dt, op=MPI.MAX)
        if it >= WARMUP:
            samples.append(slowest)
    return samples


def bench(comm, rank):
    if rank == 0:
        M = np.random.default_rng(common.S).random(SHAPE)
    else:
        M = np.empty(SHAPE, dtype=np.float64)
    ref = common.sha256_of(M) if rank == 0 else None
    ref = comm.bcast(ref, root=0)

    holder = {}

    def lower():
        holder["obj"] = comm.bcast(M if rank == 0 else None, root=0)

    def upper():
        comm.Bcast(M, root=0)

    t_low = time_bcast(comm, lower)
    ok_low = common.sha256_of(holder["obj"]) == ref
    t_up = time_bcast(comm, upper)
    ok_up = common.sha256_of(M) == ref
    oks = comm.gather((ok_low, ok_up), root=0)
    if rank == 0:
        mb = M.nbytes / 2**20
        print(f"matrix {SHAPE} float64 = {mb:.0f} MiB, {WARMUP} warmup + {ITERS} timed, "
              "time = slowest rank per iteration (MPI.Wtime)")
        print(f"{'method':<24} {'mean ms':>9} {'median':>9} {'min':>9} {'max':>9} "
              f"{'std':>7} {'GiB/s':>7}  sha ok")
        for name, t, idx in (("comm.bcast (pickle)", t_low, 0),
                             ("comm.Bcast (buffer)", t_up, 1)):
            t = np.array(t) * 1e3
            ok = all(o[idx] for o in oks)
            print(f"{name:<24} {t.mean():>9.2f} {np.median(t):>9.2f} {t.min():>9.2f} "
                  f"{t.max():>9.2f} {t.std():>7.2f} {mb / 1024 / (t.mean() / 1e3):>7.2f}  {ok}")
        print(f"speedup Bcast vs bcast (mean): {np.mean(t_low) / np.mean(t_up):.2f}x")
    return M


def noncontiguous_demo(comm, rank, M):
    view = M[:, ::2]                     # every rank builds the same strided view
    if rank == 0:
        print("\nNon-contiguous slice M[:, ::2]:")
        print(f"  shape={view.shape} strides={view.strides} "
              f"C_CONTIGUOUS={view.flags['C_CONTIGUOUS']} owns_data={view.flags['OWNDATA']}")
    try:
        comm.Bcast(view, root=0)
        status = "accepted (unexpected)"
    except Exception as exc:  # noqa: BLE001 - we want to show the exact error
        status = f"REJECTED -> {type(exc).__name__}: {exc}"
    statuses = comm.gather(status, root=0)
    if rank == 0:
        for r, s in enumerate(statuses):
            print(f"  rank {r}: comm.Bcast(M[:, ::2]) {s}")

    fixed = np.ascontiguousarray(view) if rank == 0 else np.empty(view.shape, np.float64)
    comm.Bcast(fixed, root=0)
    ok = bool(np.array_equal(fixed, view))
    oks = comm.gather(ok, root=0)
    if rank == 0:
        print(f"  with np.ascontiguousarray: shape={fixed.shape} strides={fixed.strides} "
              f"copy={fixed.nbytes / 2**20:.0f} MiB, all ranks equal to M[:, ::2]: {all(oks)}")


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.banner(comm, "Lab 1.3 pickle vs buffer broadcast")
    M = bench(comm, rank)
    noncontiguous_demo(comm, rank, M)


if __name__ == "__main__":
    main()
