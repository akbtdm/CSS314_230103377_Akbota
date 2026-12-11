Method: every probe is a fresh `mpirun -np 2` in which both ranks call the
blocking `comm.Send` before `comm.Recv`. A 2-second watchdog thread (no MPI
calls) prints DEADLOCK and `os._exit(3)` if Send has not returned in time.
Phase A runs a binary search on k (N = 2^k, k = 4..20): 2^8 elements complete
and 2^9 deadlock. Phase B runs a binary search on N inside (256, 512].
Phase C re-runs both sides of the boundary, and both results reproduce.

Result: 502 int64 = 4016 bytes still complete; 503 int64 = 4024 bytes
deadlock. `ompi_info` gives `btl_sm_eager_limit = 4096` bytes, and that
limit *includes the protocol header*. So the ob1 PML match header plus
mpi4py's buffer framing take 4096 - 4016 = 80 bytes or less, and more than
4096 - 4024 = 72 bytes. A payload of 4016 bytes still fits in one eager
fragment: Send copies it into the peer's shared-memory FIFO and returns
before any Recv is posted. From 4024 bytes upwards, ob1 switches to
rendezvous. Send pushes only the first fragment and waits for the receiver's
match/ACK, which never comes because the receiver is itself blocked in Send.
That is a circular wait, i.e. a deadlock. This boundary belongs to this
installation's sm BTL (Open MPI 5.0.11 on macOS). Another MPI library, a
network BTL or a different MCA setting would move it.

Fix: `comm.Sendrecv` posts the receive and the send as one operation, so the
library can progress both directions and no ordering dependency is left.
All 17 sizes from 128 B to 8 MiB completed. For each size, the SHA-256 of the
received buffer equals SHA-256(full(N, S + peer)) on both ranks.
