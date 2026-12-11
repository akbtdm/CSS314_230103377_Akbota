"""Lab 4.3 - Parallel Binary File I/O with Collective File Views.

Run:  mpirun -np 4 python3 lab13_mpi_io.py

ANALYSIS
    All 4 ranks open the same file output_<S>.bin with MPI.File.Open
    (MODE_WRONLY | MODE_CREATE), and Set_size(0) truncates anything left from
    an earlier run. Each rank then sets its view:
    disp = rank*25000*8, etype = filetype = MPI.INT64_T.
    So rank r sees the file as an int64 stream that starts at byte 200,000*r.
    Write_all is collective: the MPI-IO layer (ROMIO/OMPIO) can merge the four
    requests into large contiguous writes (two-phase I/O) instead of issuing
    uncoordinated small writes. On a parallel filesystem this is what avoids the
    metadata storm of file-per-process.

    Readback on rank 0 with plain np.fromfile: 800,000 bytes = 100,000 int64.
    The data equals the expected layout S + r*100000 + k exactly. Each 25,000
    block is contiguous (+1 steps) and the whole file is strictly increasing,
    with gaps of 75,001 between blocks because the rank stride is 100,000 but
    only 25,000 values are written per rank. The file is deleted after
    verification (os.path.exists -> False). The run is deterministic for a given
    S.

CAPTURED OUTPUT (logs/lab13.txt, produced by ./run_all.sh)
    $ mpirun -np 4 python3 lab13_mpi_io.py
    === Lab 4.3 MPI-IO collective write ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=4 MPI=Open MPI v5.0.11
    PIDs: r0=96820, r1=96821, r2=96822, r3=96823
    file: output_2968571781.bin
      rank 0: Set_view(disp=     0 B = rank*25000*8), Write_all 25000 int64 in 1.65 ms
      rank 1: Set_view(disp=200000 B = rank*25000*8), Write_all 25000 int64 in 0.99 ms
      rank 2: Set_view(disp=400000 B = rank*25000*8), Write_all 25000 int64 in 1.44 ms
      rank 3: Set_view(disp=600000 B = rank*25000*8), Write_all 25000 int64 in 1.26 ms
    np.fromfile readback: 100000 int64 (800000 bytes)
      block 0: first=2968571781 last=2968596780 (expected first S+0*100000=2968571781)
      block 1: first=2968671781 last=2968696780 (expected first S+1*100000=2968671781)
      block 2: first=2968771781 last=2968796780 (expected first S+2*100000=2968771781)
      block 3: first=2968871781 last=2968896780 (expected first S+3*100000=2968871781)
      check file size == size*25000*8: True
      check element count: True
      check equals S + r*100000 + k layout: True
      check strictly increasing: True
      check each rank block contiguous (+1 steps): True
    deleted after verification: True
    [exit code 0]
"""
import os

import mpilab_common as common
import numpy as np
from mpi4py import MPI

N_LOCAL = 25_000
ITEM = 8                                   # bytes per int64
HERE = os.path.dirname(os.path.abspath(__file__))


def write_collective(comm, path):
    rank = comm.Get_rank()
    local = common.S + rank * 100_000 + np.arange(N_LOCAL, dtype=np.int64)
    fh = MPI.File.Open(comm, path, MPI.MODE_WRONLY | MPI.MODE_CREATE)
    fh.Set_size(0)                          # truncate leftovers from an earlier run
    disp = rank * N_LOCAL * ITEM
    fh.Set_view(disp=disp, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    t0 = MPI.Wtime()
    fh.Write_all(local)
    dt = MPI.Wtime() - t0
    fh.Close()
    return disp, dt


def verify(path, size):
    data = np.fromfile(path, dtype=np.int64)
    expected = np.concatenate([common.S + r * 100_000 + np.arange(N_LOCAL, dtype=np.int64)
                               for r in range(size)])
    file_bytes = os.path.getsize(path)
    checks = {
        "file size == size*25000*8": file_bytes == size * N_LOCAL * ITEM,
        "element count": data.size == size * N_LOCAL,
        "equals S + r*100000 + k layout": bool(np.array_equal(data, expected)),
        "strictly increasing": bool(np.all(np.diff(data) > 0)),
        "each rank block contiguous (+1 steps)": all(
            bool(np.all(np.diff(data[r * N_LOCAL:(r + 1) * N_LOCAL]) == 1)) for r in range(size)),
    }
    return data, file_bytes, checks


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    common.banner(comm, "Lab 4.3 MPI-IO collective write")
    path = os.path.join(HERE, f"output_{common.S}.bin")
    disp, dt = write_collective(comm, path)
    rows = comm.gather((rank, disp, dt), root=0)
    comm.Barrier()
    if rank != 0:
        return
    print(f"file: {os.path.basename(path)}")
    for r, d, t in rows:
        print(f"  rank {r}: Set_view(disp={d:>6} B = rank*25000*8), Write_all {N_LOCAL} int64 "
              f"in {t * 1e3:.2f} ms")
    data, nbytes, checks = verify(path, size)
    print(f"np.fromfile readback: {data.size} int64 ({nbytes} bytes)")
    for r in range(size):
        blk = data[r * N_LOCAL:(r + 1) * N_LOCAL]
        print(f"  block {r}: first={blk[0]} last={blk[-1]} (expected first S+{r}*100000={common.S + r * 100_000})")
    for name, ok in checks.items():
        print(f"  check {name}: {ok}")
    os.remove(path)
    print(f"deleted after verification: {not os.path.exists(path)}")
    assert all(checks.values())


if __name__ == "__main__":
    main()
