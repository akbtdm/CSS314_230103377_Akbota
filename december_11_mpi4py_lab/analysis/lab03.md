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
