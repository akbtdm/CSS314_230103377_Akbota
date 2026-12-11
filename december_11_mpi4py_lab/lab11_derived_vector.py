"""Lab 4.1 - Strided Column Extraction via MPI Derived Vector Datatypes.

Run:  mpirun -np 2 python3 lab11_derived_vector.py

ANALYSIS
    Datatype: MPI.DOUBLE.Create_vector(count=1000, blocklength=1, stride=1000)
    selects 1000 doubles, each 1000 elements (8000 B) after the previous one. Its
    size is 8000 B (the data actually moved), and its extent is 7,992,008 B
    (from the first to the last selected byte). After Commit(), MPI can
    gather/scatter it directly from the strided memory.

    Column c = S % 1000 = 781. The send buffer is `M.reshape(-1)[781:]`, a
    view: shares_memory = True, OWNDATA = False, byte offset 6248 = 781 x 8.
    This only moves the start address to element (0, 781) and copies no data.
    One `comm.Send([view, 1, vec])` sends the whole column. tracemalloc on rank
    0 measured only 976 B peak / 744 B growth of Python allocations during the
    Send (Python bookkeeping). An 8000 B copy of the column (M[:, c].copy() or
    np.ascontiguousarray) would show up as at least 8000 B.

    Rank 1 receives into a contiguous np.empty(1000) (Get_count = 1000 doubles).
    It rebuilds M from S itself and compares raw bytes: bit-for-bit identical,
    with equal SHA-256 prefixes. dtype.Free() sets the handle to DATATYPE_NULL.
    This is the zero-copy alternative to the np.ascontiguousarray copy in lab03.

CAPTURED OUTPUT (logs/lab11.txt, produced by ./run_all.sh)
    $ mpirun -np 2 python3 lab11_derived_vector.py
    === Lab 4.1 derived vector datatype ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=2 MPI=Open MPI v5.0.11
    PIDs: r0=96808, r1=96809
    matrix (1000, 1000) float64 seeded with S, column c = S % 1000 = 781
    Create_vector(count=1000, blocklength=1, stride=1000): size=8000 B (= 1000 doubles), lb=0, extent=7992008 B
    send buffer = M.reshape(-1)[781:] -> shares memory with M: True, owns data: False, byte offset 6248 = 781 x 8
    Python allocations during Send: peak 976 B, growth 744 B (an 8000 B column copy would show up here)
    rank 1 received 1000 doubles, first 3 = [0.6382916375166141, 0.28357151953586135, 0.49990687794516153]
    sha256 recv[:16]=e5429096b5b35293  sha256 M[:, c][:16]=e5429096b5b35293
    bit-for-bit equal: True; vec.Free() -> DATATYPE_NULL: True
    [exit code 0]
"""
import tracemalloc

import mpilab_common as common
import numpy as np
from mpi4py import MPI

ROWS = COLS = 1000
TAG = 11


def make_matrix():
    return np.random.default_rng(common.S).random((ROWS, COLS))


def sender(comm, col):
    M = make_matrix()
    vec = MPI.DOUBLE.Create_vector(count=ROWS, blocklength=1, stride=COLS)
    vec.Commit()
    # Start the message at element (0, col): a flat *view* with an offset, not a copy.
    start = M.reshape(-1)[col:]
    lb, extent = vec.Get_extent()
    info = {
        "view_shares_memory": bool(np.shares_memory(start, M)),
        "view_owns_data": bool(start.flags["OWNDATA"]),
        "byte_offset": start.__array_interface__["data"][0] - M.__array_interface__["data"][0],
        "type_size": vec.Get_size(),
        "type_extent": extent,
        "type_lb": lb,
    }
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    comm.Send([start, 1, vec], dest=1, tag=TAG)            # ONE Send of the whole column
    peak = tracemalloc.get_traced_memory()[1]
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    grew = sum(s.size_diff for s in snap_after.compare_to(snap_before, "filename") if s.size_diff > 0)
    info["py_alloc_peak_during_send_B"] = peak
    info["py_alloc_growth_B"] = grew
    vec.Free()
    info["freed"] = vec == MPI.DATATYPE_NULL
    return info


def receiver(comm, col):
    recv = np.empty(ROWS, dtype=np.float64)                  # contiguous 1D target
    status = MPI.Status()
    comm.Recv(recv, source=0, tag=TAG, status=status)
    reference = make_matrix()[:, col]                        # rebuilt locally from S
    same_bits = recv.tobytes() == reference.tobytes()
    return {
        "recv_count_doubles": status.Get_count(MPI.DOUBLE),
        "bit_identical": same_bits,
        "sha_recv": common.sha256_of(recv)[:16],
        "sha_ref": common.sha256_of(np.ascontiguousarray(reference))[:16],
        "first3": recv[:3].tolist(),
    }


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.banner(comm, "Lab 4.1 derived vector datatype")
    col = common.S % COLS
    info = sender(comm, col) if rank == 0 else receiver(comm, col)
    both = comm.gather(info, root=0)
    if rank != 0:
        return
    snd, rcv = both
    print(f"matrix ({ROWS}, {COLS}) float64 seeded with S, column c = S % 1000 = {col}")
    print(f"Create_vector(count={ROWS}, blocklength=1, stride={COLS}): size={snd['type_size']} B "
          f"(= {snd['type_size'] // 8} doubles), lb={snd['type_lb']}, extent={snd['type_extent']} B")
    print(f"send buffer = M.reshape(-1)[{col}:] -> shares memory with M: "
          f"{snd['view_shares_memory']}, owns data: {snd['view_owns_data']}, "
          f"byte offset {snd['byte_offset']} = {col} x 8")
    print(f"Python allocations during Send: peak {snd['py_alloc_peak_during_send_B']} B, "
          f"growth {snd['py_alloc_growth_B']} B (an 8000 B column copy would show up here)")
    print(f"rank 1 received {rcv['recv_count_doubles']} doubles, first 3 = {rcv['first3']}")
    print(f"sha256 recv[:16]={rcv['sha_recv']}  sha256 M[:, c][:16]={rcv['sha_ref']}")
    print(f"bit-for-bit equal: {rcv['bit_identical']}; vec.Free() -> DATATYPE_NULL: {snd['freed']}")
    assert rcv["bit_identical"] and snd["freed"]


if __name__ == "__main__":
    main()
