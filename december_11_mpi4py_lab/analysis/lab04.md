Every mode sends the full 2,000,000-double vector (15.3 MiB) for exactly
size = 8 hops with Irecv/Isend. Every rank gets its own initial vector back
after the 8 hops: both np.allclose and np.array_equal are True in all modes.
The per-hop work is 48 matvecs with an independent 512x512 matrix (2 MiB,
stays in L2).

Measured on this M4 (medians of 15 ring trips, see table): comm-only about
31 ms per trip, compute-only about 21 ms, serialized about 64 ms. The
serialized time is more than comm + compute because the ring couples
neighbours: a rank's Waitall cannot finish until its left neighbour has done
its own compute and reached its MPI call.

Plain overlap (compute between posting and Waitall) saved only about 3 ms,
roughly 15% of the hideable time. The reason is progress. Open MPI's sm BTL
on macOS has no single-copy mechanism (no CMA/XPMEM/KNEM), so a 15 MiB
message is moved as many rendezvous fragments copied through shared memory.
Open MPI has no asynchronous progress thread, so those fragments are only
pushed while the process is inside an MPI call. A rank that is busy in NumPy
code is not moving data. Breaking the compute into 48 chunks with
`MPI.Request.Testall` between them drives the progress engine and gives the
best result: about 6 ms saved, 26% of the hideable time, a 1.10x speedup
over serialized.

There is a second limit: comm (memcpy) and compute share the same memory
system, so even perfect overlap cannot hide everything. Across repeated runs
the overlap gains varied between about 2% and 30% (E/P-core scheduling, no
pinning on macOS, see lab01). The overlapped+Testall variant was usually the
best.
