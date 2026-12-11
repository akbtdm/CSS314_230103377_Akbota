"""Lab 1.4 - Non-Blocking Ring Shift with Latency Hiding.

Run:  mpirun -np 8 python3 lab04_ring_overlap.py

ANALYSIS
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

CAPTURED OUTPUT (logs/lab04.txt, produced by ./run_all.sh)
    $ mpirun -np 8 python3 lab04_ring_overlap.py
    === Lab 1.4 ring overlap ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=8 MPI=Open MPI v5.0.11
    PIDs: r0=96710, r1=96711, r2=96712, r3=96713, r4=96714, r5=96715, r6=96716, r7=96717
    ring of 8 ranks, vector 2000000 float64 = 15.3 MiB/hop, 8 hops/trip, work/hop = 48 matvecs 512x512, median of 15 trips
    initial value rank0 = (S%97)+0*0.5 = 77.0
    mode                  median s    min s   ms/hop  vector home (allclose)
    comm-only               0.0313   0.0287     3.92  True
    compute-only            0.0213   0.0202     2.67  True
    serialized              0.0644   0.0572     8.05  True
    overlapped              0.0613   0.0548     7.66  True
    overlapped+Testall      0.0588   0.0543     7.35  True
    overlapped: saves 3.2 ms vs serialized = 15% of the hideable time (min(comm, compute) = 21.3 ms); speedup 1.05x
    overlapped+Testall: saves 5.6 ms vs serialized = 26% of the hideable time (min(comm, compute) = 21.3 ms); speedup 1.10x
    [exit code 0]
"""
import mpilab_common as common
import numpy as np
from mpi4py import MPI

N_VEC = 2_000_000
MAT_N = 512             # local matrix (2 MiB, stays in L2 -> compute-bound)
MATVEC_REPS = 48        # matvecs per hop (tuned so compute ~ comm time)
POLL_CHUNKS = 48        # Testall calls per hop in the "polled" variant
REPEATS = 15            # full ring trips per mode; median reported
TAG = 4


class RingWorker:
    def __init__(self, comm):
        self.comm = comm
        self.rank, self.size = comm.Get_rank(), comm.Get_size()
        self.right = (self.rank + 1) % self.size
        self.left = (self.rank - 1) % self.size
        self.initial = np.full(N_VEC, (common.S % 97) + self.rank * 0.5)
        rng = np.random.default_rng(common.S + 1000 + self.rank)
        self.A = rng.random((MAT_N, MAT_N))
        self.x = rng.random(MAT_N)
        self.acc = 0.0

    def compute(self, reps):
        """Heavy local work, independent of the buffers in flight."""
        for _ in range(reps):
            self.acc += float(self.x @ (self.A @ self.x))

    def post(self, sendbuf, recvbuf):
        return [self.comm.Irecv(recvbuf, source=self.left, tag=TAG),
                self.comm.Isend(sendbuf, dest=self.right, tag=TAG)]

    def hop(self, mode, sendbuf, recvbuf):
        if mode == "compute-only":
            self.compute(MATVEC_REPS)       # no transfer: buffers left untouched
            return
        reqs = self.post(sendbuf, recvbuf)
        if mode == "serialized":
            MPI.Request.Waitall(reqs)
            self.compute(MATVEC_REPS)
        elif mode == "overlapped":
            self.compute(MATVEC_REPS)
            MPI.Request.Waitall(reqs)
        elif mode == "overlapped+Testall":
            per = MATVEC_REPS // POLL_CHUNKS
            for _ in range(POLL_CHUNKS):
                self.compute(per)
                MPI.Request.Testall(reqs)      # drives MPI progress engine
            MPI.Request.Waitall(reqs)
        elif mode == "comm-only":
            MPI.Request.Waitall(reqs)
        else:
            raise ValueError(mode)

    def trip(self, mode):
        """size hops around the ring; returns (seconds, vector back home?)."""
        cur, nxt = self.initial.copy(), np.empty(N_VEC)
        self.comm.Barrier()
        t0 = MPI.Wtime()
        for _ in range(self.size):
            self.hop(mode, cur, nxt)
            cur, nxt = nxt, cur
        dt = MPI.Wtime() - t0
        if mode == "compute-only":
            home = True                     # nothing was moved, nothing to verify
        else:
            home = bool(np.allclose(cur, self.initial)) and bool(np.array_equal(cur, self.initial))
        return self.comm.allreduce(dt, op=MPI.MAX), self.comm.allreduce(home, op=MPI.LAND)


def main():
    comm = MPI.COMM_WORLD
    common.banner(comm, "Lab 1.4 ring overlap")
    w = RingWorker(comm)
    w.trip("overlapped")                                  # warm-up
    modes = ["comm-only", "compute-only", "serialized", "overlapped", "overlapped+Testall"]
    res = {}
    for m in modes:
        runs = [w.trip(m) for _ in range(REPEATS)]
        res[m] = (float(np.median([r[0] for r in runs])),
                  float(np.min([r[0] for r in runs])),
                  all(r[1] for r in runs))
    if w.rank != 0:
        return
    print(f"ring of {w.size} ranks, vector {N_VEC} float64 = {N_VEC * 8 / 2**20:.1f} MiB/hop, "
          f"{w.size} hops/trip, work/hop = {MATVEC_REPS} matvecs {MAT_N}x{MAT_N}, "
          f"median of {REPEATS} trips")
    print(f"initial value rank0 = (S%97)+0*0.5 = {common.S % 97 + 0.0}")
    print(f"{'mode':<20} {'median s':>9} {'min s':>8} {'ms/hop':>8}  vector home (allclose)")
    for m in modes:
        med, mn, ok = res[m]
        print(f"{m:<20} {med:>9.4f} {mn:>8.4f} {1e3 * med / w.size:>8.2f}  {ok}")
    comm_t, comp_t = res["comm-only"][0], res["compute-only"][0]
    ser = res["serialized"][0]
    for m in ("overlapped", "overlapped+Testall"):
        saved = ser - res[m][0]
        print(f"{m}: saves {saved * 1e3:.1f} ms vs serialized = "
              f"{100 * saved / min(comm_t, comp_t):.0f}% of the hideable time "
              f"(min(comm, compute) = {1e3 * min(comm_t, comp_t):.1f} ms); "
              f"speedup {ser / res[m][0]:.2f}x")


if __name__ == "__main__":
    main()
