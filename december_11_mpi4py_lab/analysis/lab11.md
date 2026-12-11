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
