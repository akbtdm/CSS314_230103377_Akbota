"""Lab 2.2 - Uneven Scatterv / Gatherv Displacement Corruption.

Run (driver, NOT under mpirun - launches -np 3, 5, 7 itself):
      python3 lab06_scatterv_repair.py
Child modes:  mpirun -np P python3 lab06_scatterv_repair.py --main | --bug2

ANALYSIS
    L = 1000 + (S % 313) = 1279. It is not divisible by 3, 5 or 7
    (remainders 1, 4, 5).

    Bug 1 - element loss: counts = [L//P]*P add up to P*(L//P) < L, so the last
    L % P elements are never scattered or gathered. Measured: 1/4/5 elements
    (indices 1274..1278) stay NaN in out_arr on -np 3/5/7.

    Bug 2 - buffer sizing: local_buf = np.empty(L//P) on every rank. With the
    counts corrected, the low ranks have to receive L//P + 1 elements. Rank 0
    (the root) gets MPI_ERR_TRUNCATE on its own block and leaves Scatterv
    without ever sending the other ranks their blocks, so ranks 1..P-1 hang in
    Scatterv (detected by the 3 s watchdog). The real failure mode is one error
    plus a collective hang. out_arr also has to be allocated with length L on
    the root only.

    Bug 3 - type/layout assumption: the [buf, counts, displs, MPI.DOUBLE]
    description is never checked against the array's dtype. If global_arr is
    built as int64 (np.arange, rounding, ...), its bytes are read as doubles:
    4, 3, 3 arrive as 2e-323, 1.5e-323 (denormals), with no error at all. The
    same applies to non-contiguous or Fortran-ordered inputs, whose element
    order would not match the displacements.

    Fix (any L, P): counts[r] = L//P + (1 if r < L%P else 0); displs = exclusive
    prefix sum of counts; local_buf sized counts[rank]; global and result arrays
    forced to C-contiguous float64 with np.ascontiguousarray(..., float64);
    send/recv buffers given only on the root. Verification: the serial reference
    is sin(x) + owner_rank, where owner = np.repeat(arange(P), counts). It is
    compared with np.array_equal (zero tolerance): 0 mismatches, max |diff| =
    0.0 on -np 3, 5 and 7.

CAPTURED OUTPUT (logs/lab06.txt, produced by ./run_all.sh)
    $ python3 lab06_scatterv_repair.py
    === Lab 2.2 driver: S=2968571781, L=1279, runs -np (3, 5, 7) ===
    === Lab 2.2 Scatterv repair, -np 3 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=3 MPI=Open MPI v5.0.11
    PIDs: r0=96726, r1=96727, r2=96728
    L = 1000 + (S % 313) = 1279, P = 3, L // P = 426, L % P = 1
    [bug 1 element loss]   counts=[426, 426, 426] sum=1278 vs L=1279: 1 elements never scattered/gathered, indices [1278]
    [bug 3 type/layout]    int64 bytes sent as MPI.DOUBLE: first ints [4, 3, 3] arrive as [2e-323, 1.5e-323, 1.5e-323] (silent reinterpretation)
    [fixed] counts=[427, 426, 426]
            displs=[0, 427, 853]  sum(counts)=1279 == L: True
            zero-tolerance np.array_equal(out, serial)=True, mismatches=0, max|diff|=0.0e+00
            PASS -np 3: all 1279 elements bit-identical
    [bug 2 buffer sizing]  counts fixed, local_buf still L//P=426 (mpirun rc=4):
      rank 0: needs 427, buffer 426 -> MPI.Exception class 15: MPI_ERR_TRUNCATE: message truncated
      rank 1: needs 426, buffer 426 -> HANG: still blocked in Scatterv after 3 s
      rank 2: needs 426, buffer 426 -> HANG: still blocked in Scatterv after 3 s
    === Lab 2.2 Scatterv repair, -np 5 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=5 MPI=Open MPI v5.0.11
    PIDs: r0=96734, r1=96735, r2=96736, r3=96737, r4=96738
    L = 1000 + (S % 313) = 1279, P = 5, L // P = 255, L % P = 4
    [bug 1 element loss]   counts=[255, 255, 255, 255, 255] sum=1275 vs L=1279: 4 elements never scattered/gathered, indices [1275, 1276, 1277, 1278]
    [bug 3 type/layout]    int64 bytes sent as MPI.DOUBLE: first ints [4, 3, 3] arrive as [2e-323, 1.5e-323, 1.5e-323] (silent reinterpretation)
    [fixed] counts=[256, 256, 256, 256, 255]
            displs=[0, 256, 512, 768, 1024]  sum(counts)=1279 == L: True
            zero-tolerance np.array_equal(out, serial)=True, mismatches=0, max|diff|=0.0e+00
            PASS -np 5: all 1279 elements bit-identical
    [bug 2 buffer sizing]  counts fixed, local_buf still L//P=255 (mpirun rc=4):
      rank 0: needs 256, buffer 255 -> MPI.Exception class 15: MPI_ERR_TRUNCATE: message truncated
      rank 1: needs 256, buffer 255 -> HANG: still blocked in Scatterv after 3 s
      rank 2: needs 256, buffer 255 -> HANG: still blocked in Scatterv after 3 s
      rank 3: needs 256, buffer 255 -> HANG: still blocked in Scatterv after 3 s
      rank 4: needs 255, buffer 255 -> HANG: still blocked in Scatterv after 3 s
    === Lab 2.2 Scatterv repair, -np 7 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=7 MPI=Open MPI v5.0.11
    PIDs: r0=96748, r1=96749, r2=96750, r3=96751, r4=96752, r5=96753, r6=96754
    L = 1000 + (S % 313) = 1279, P = 7, L // P = 182, L % P = 5
    [bug 1 element loss]   counts=[182, 182, 182, 182, 182, 182, 182] sum=1274 vs L=1279: 5 elements never scattered/gathered, indices [1274, 1275, 1276, 1277, 1278]
    [bug 3 type/layout]    int64 bytes sent as MPI.DOUBLE: first ints [4, 3, 3] arrive as [2e-323, 1.5e-323, 1.5e-323] (silent reinterpretation)
    [fixed] counts=[183, 183, 183, 183, 183, 182, 182]
            displs=[0, 183, 366, 549, 732, 915, 1097]  sum(counts)=1279 == L: True
            zero-tolerance np.array_equal(out, serial)=True, mismatches=0, max|diff|=0.0e+00
            PASS -np 7: all 1279 elements bit-identical
    [bug 2 buffer sizing]  counts fixed, local_buf still L//P=182 (mpirun rc=4):
      rank 0: needs 183, buffer 182 -> MPI.Exception class 15: MPI_ERR_TRUNCATE: message truncated
      rank 1: needs 183, buffer 182 -> HANG: still blocked in Scatterv after 3 s
      rank 2: needs 183, buffer 182 -> HANG: still blocked in Scatterv after 3 s
      rank 3: needs 183, buffer 182 -> HANG: still blocked in Scatterv after 3 s
      rank 4: needs 183, buffer 182 -> HANG: still blocked in Scatterv after 3 s
      rank 5: needs 182, buffer 182 -> HANG: still blocked in Scatterv after 3 s
      rank 6: needs 182, buffer 182 -> HANG: still blocked in Scatterv after 3 s

    SUMMARY: zero-tolerance verification on -np (3, 5, 7): ALL PASS
    [exit code 0]
"""
import os
import subprocess
import sys
import threading
import time

import numpy as np
from machine_seed import S

L = 1000 + (S % 313)
RANK_COUNTS = (3, 5, 7)
HANG_WATCHDOG_S = 3.0
HERE = os.path.dirname(os.path.abspath(__file__))


def make_global(dtype=np.float64):
    return (np.random.default_rng(S).random(L) * 10.0).astype(dtype)


# ------------------------------------------------------------ faulty forms
def faulty_as_written(comm, rank, size):
    """Bug 1: counts/displs ignore L % size -> tail elements are never moved."""
    from mpi4py import MPI
    global_arr = make_global() if rank == 0 else None
    out_arr = np.full(L, np.nan) if rank == 0 else None
    counts = [L // size] * size
    displs = [i * (L // size) for i in range(size)]
    local_buf = np.empty(L // size, dtype=np.float64)
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)
    if rank == 0:
        lost = np.flatnonzero(np.isnan(out_arr))
        print(f"[bug 1 element loss]   counts={counts} sum={sum(counts)} vs L={L}: "
              f"{lost.size} elements never scattered/gathered, indices {lost.tolist()}")


def faulty_buffer_size(comm, rank, size):
    """Bug 2: counts repaired but local_buf still sized L // size (run under watchdog)."""
    from mpi4py import MPI
    global_arr = make_global() if rank == 0 else None
    counts, displs = fixed_layout(size)
    local_buf = np.empty(L // size, dtype=np.float64)

    def on_hang():
        print(f"  rank {rank}: needs {counts[rank]}, buffer {local_buf.size} -> "
              f"HANG: still blocked in Scatterv after {HANG_WATCHDOG_S:.0f} s", flush=True)
        os._exit(4)

    watchdog = threading.Timer(HANG_WATCHDOG_S, on_hang)
    watchdog.start()
    try:
        comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
        msg = "ok"
    except MPI.Exception as exc:
        msg = f"MPI.Exception class {exc.Get_error_class()}: {exc.Get_error_string().strip()}"
    if msg != "ok":
        watchdog.cancel()
    print(f"  rank {rank}: needs {counts[rank]}, buffer {local_buf.size} -> {msg}", flush=True)
    if msg != "ok":
        time.sleep(HANG_WATCHDOG_S + 2)   # stay alive so the peers' hang is observed
        os._exit(5)
    watchdog.join()


def faulty_dtype(comm, rank, size):
    from mpi4py import MPI
    """Bug 3: global_arr built as int64 but described as MPI.DOUBLE."""
    counts, displs = fixed_layout(size)
    global_int = np.round(make_global()).astype(np.int64) if rank == 0 else None
    local_buf = np.empty(counts[rank], dtype=np.float64)
    comm.Scatterv([global_int, counts, displs, MPI.DOUBLE], local_buf, root=0)
    sample = comm.gather(local_buf[:3].tolist(), root=0)
    if rank == 0:
        print(f"[bug 3 type/layout]    int64 bytes sent as MPI.DOUBLE: first ints "
              f"{global_int[:3].tolist()} arrive as {sample[0]} (silent reinterpretation)")


# ------------------------------------------------------------------- fixed
def fixed_layout(size):
    base, rem = divmod(L, size)
    counts = [base + (1 if r < rem else 0) for r in range(size)]
    displs = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(int).tolist()
    return counts, displs


def fixed_run(comm, rank, size):
    from mpi4py import MPI
    counts, displs = fixed_layout(size)
    global_arr = np.ascontiguousarray(make_global(), dtype=np.float64) if rank == 0 else None
    out_arr = np.empty(L, dtype=np.float64) if rank == 0 else None
    local_buf = np.empty(counts[rank], dtype=np.float64)
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_out = np.ascontiguousarray(np.sin(local_buf) + rank, dtype=np.float64)
    comm.Gatherv(local_out, [out_arr, counts, displs, MPI.DOUBLE], root=0)
    if rank == 0:
        owner = np.repeat(np.arange(size), counts)
        reference = np.sin(global_arr) + owner           # serial NumPy reference
        exact = bool(np.array_equal(out_arr, reference))
        mism = int(np.count_nonzero(out_arr != reference))
        print(f"[fixed] counts={counts}")
        print(f"        displs={displs}  sum(counts)={sum(counts)} == L: {sum(counts) == L}")
        print(f"        zero-tolerance np.array_equal(out, serial)={exact}, "
              f"mismatches={mism}, max|diff|={np.max(np.abs(out_arr - reference)):.1e}")
        assert exact, "parallel result differs from serial reference"
        print(f"        PASS -np {size}: all {L} elements bit-identical")


def child(mode):
    import mpilab_common as common
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    if mode == "--bug2":
        faulty_buffer_size(comm, rank, size)
        return
    common.banner(comm, f"Lab 2.2 Scatterv repair, -np {size}")
    if rank == 0:
        print(f"L = 1000 + (S % 313) = {L}, P = {size}, L // P = {L // size}, L % P = {L % size}")
    faulty_as_written(comm, rank, size)
    faulty_dtype(comm, rank, size)
    fixed_run(comm, rank, size)


def launch(nprocs, mode):
    cmd = ["mpirun", "-np", str(nprocs), sys.executable, __file__, mode]
    res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=120)
    return res.returncode, res.stdout


def main():
    print(f"=== Lab 2.2 driver: S={S}, L={L}, runs -np {RANK_COUNTS} ===")
    all_pass = True
    for p in RANK_COUNTS:
        rc, out = launch(p, "--main")
        print(out, end="")
        all_pass &= rc == 0 and f"PASS -np {p}" in out
        rc2, out2 = launch(p, "--bug2")
        lines = sorted(ln for ln in out2.splitlines() if ln.startswith("  rank"))
        print(f"[bug 2 buffer sizing]  counts fixed, local_buf still L//P={L // p} "
              f"(mpirun rc={rc2}):")
        print("\n".join(lines))
    print(f"\nSUMMARY: zero-tolerance verification on -np {RANK_COUNTS}: "
          f"{'ALL PASS' if all_pass else 'FAILURE'}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1])
    else:
        main()
