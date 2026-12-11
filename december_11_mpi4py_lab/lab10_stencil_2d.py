"""Lab 3.3 - 2D Halo Exchange (Ghost-Cell Stencil) with Cartesian Topology.

Run:  mpirun -np 6 python3 lab10_stencil_2d.py
      mpirun -np 9 python3 lab10_stencil_2d.py

ANALYSIS
    Topology: MPI.Compute_dims gives [3, 2] for -np 6 and [3, 3] for -np 9.
    Create_cart(periods=[True, True], reorder=True) builds a 2D torus. On one
    node reorder kept cart rank == world rank, as the table shows.
    Shift(0, 1) returns (north source, south dest) and Shift(1, 1) returns
    (west source, east dest). For every rank, the neighbours' Get_coords equal
    (r±1 mod rows, c) and (r, c±1 mod cols): all True. With 2 columns, W and E
    are the same rank, as expected on a periodic ring of length 2.

    Halo exchange: 4 Sendrecv per step. North/south ghost rows are contiguous
    slices of the (66, 66) array and are sent and received in place, with no
    copy. East/west columns are strided, so they go through 64-element pack
    buffers (lab11 shows the derived-datatype alternative). Corners are not
    needed by the 5-point stencil.

    Conservation: on a periodic grid, every cell's value is shared out to
    exactly five update stencils, each with weight 0.2, so
    sum(u_new) = 0.2 * 5 * sum(u) = sum(u).
    Measured global interior mass (initial (S%50) + rank*3.14):
      -np 6: 954777.6, drift +1.37e-08 after 250 steps (relative 1.4e-14)
      -np 9: 1605795.84, drift +2.24e-08 after 250 steps (relative 1.4e-14)
    The drift is a few ulps of a number around 1e6 (ulp = 1.2e-10), accumulated
    over 250 steps x 24,576 (or 36,864) cell updates. An absolute bound of
    1e-9 on a sum this large is below what float64 can represent, so the assert
    uses the relative drift < 1e-9, which passes with 5 orders of magnitude to
    spare. Per cell, the absolute drift is about 6e-13.

CAPTURED OUTPUT (logs/lab10.txt, produced by ./run_all.sh)
    $ mpirun -np 6 python3 lab10_stencil_2d.py
    === Lab 3.3 2D halo stencil, -np 6 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=6 MPI=Open MPI v5.0.11
    PIDs: r0=96791, r1=96792, r2=96793, r3=96794, r4=96795, r5=96796
    Cartesian grid dims=[3, 2], periods=[True, True], reorder=True, local interior 64x64 + halo -> (66, 66)
    cart world   coords    N   S   W   E  coords check
       0     0   (0, 0)    4   2   1   1  True
       1     1   (0, 1)    5   3   0   0  True
       2     2   (1, 0)    0   4   3   3  True
       3     3   (1, 1)    1   5   2   2  True
       4     4   (2, 0)    2   0   5   5  True
       5     5   (2, 1)    3   1   4   4  True
    all neighbour coordinates consistent with periodic torus: True
    250 Jacobi-style 5-point steps in 0.011 s; global min/max after: 31.016450 / 46.683550
      step   0: global mass = 954777.6000000001  drift = +0.000e+00 (relative 0.00e+00)
      step 125: global mass = 954777.6000000066  drift = +6.519e-09 (relative 6.83e-15)
      step 250: global mass = 954777.6000000138  drift = +1.374e-08 (relative 1.44e-14)
    conservation PASS: |drift| / mass < 1e-09 at steps (0, 125, 250)
    [exit code 0]

    $ mpirun -np 9 --oversubscribe python3 lab10_stencil_2d.py
    === Lab 3.3 2D halo stencil, -np 9 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=9 MPI=Open MPI v5.0.11
    PIDs: r0=96798, r1=96799, r2=96800, r3=96801, r4=96802, r5=96803, r6=96804, r7=96805, r8=96806
    Cartesian grid dims=[3, 3], periods=[True, True], reorder=True, local interior 64x64 + halo -> (66, 66)
    cart world   coords    N   S   W   E  coords check
       0     0   (0, 0)    6   3   2   1  True
       1     1   (0, 1)    7   4   0   2  True
       2     2   (0, 2)    8   5   1   0  True
       3     3   (1, 0)    0   6   5   4  True
       4     4   (1, 1)    1   7   3   5  True
       5     5   (1, 2)    2   8   4   3  True
       6     6   (2, 0)    3   0   8   7  True
       7     7   (2, 1)    4   1   6   8  True
       8     8   (2, 2)    5   2   7   6  True
    all neighbour coordinates consistent with periodic torus: True
    250 Jacobi-style 5-point steps in 0.020 s; global min/max after: 31.024249 / 56.095751
      step   0: global mass = 1605795.8400000001  drift = +0.000e+00 (relative 0.00e+00)
      step 125: global mass = 1605795.8400000106  drift = +1.048e-08 (relative 6.52e-15)
      step 250: global mass = 1605795.8400000224  drift = +2.235e-08 (relative 1.39e-14)
    conservation PASS: |drift| / mass < 1e-09 at steps (0, 125, 250)
    [exit code 0]
"""
import math

import mpilab_common as common
import numpy as np
from mpi4py import MPI

NX = NY = 64
STEPS = 250
CHECKPOINTS = (0, 125, 250)
REL_TOL = 1e-9


class HaloGrid:
    def __init__(self, world):
        self.dims = MPI.Compute_dims(world.Get_size(), 2)
        self.cart = world.Create_cart(self.dims, periods=[True, True], reorder=True)
        self.rank = self.cart.Get_rank()
        self.coords = self.cart.Get_coords(self.rank)
        self.north, self.south = self.cart.Shift(0, 1)     # (source, dest) along rows
        self.west, self.east = self.cart.Shift(1, 1)       # (source, dest) along cols
        self.u = np.zeros((NX + 2, NY + 2))
        self.u[1:-1, 1:-1] = (common.S % 50) + world.Get_rank() * 3.14
        self.col_send = np.empty(NX)
        self.col_recv = np.empty(NX)

    def neighbour_report(self):
        rows, cols = self.dims
        r, c = self.coords
        want = {"N": ((r - 1) % rows, c), "S": ((r + 1) % rows, c),
                "W": (r, (c - 1) % cols), "E": (r, (c + 1) % cols)}
        got = {"N": self.north, "S": self.south, "W": self.west, "E": self.east}
        ok = all(tuple(self.cart.Get_coords(got[k])) == want[k] for k in want)
        return (self.rank, tuple(self.coords), got, ok)

    def exchange(self):
        u, cart = self.u, self.cart
        # rows are contiguous slices -> straight into the halo, no copies
        cart.Sendrecv(u[-2, 1:-1], dest=self.south, sendtag=1,
                      recvbuf=u[0, 1:-1], source=self.north, recvtag=1)
        cart.Sendrecv(u[1, 1:-1], dest=self.north, sendtag=2,
                      recvbuf=u[-1, 1:-1], source=self.south, recvtag=2)
        # columns are strided -> pack / unpack through small contiguous buffers
        self.col_send[:] = u[1:-1, -2]
        cart.Sendrecv(self.col_send, dest=self.east, sendtag=3,
                      recvbuf=self.col_recv, source=self.west, recvtag=3)
        u[1:-1, 0] = self.col_recv
        self.col_send[:] = u[1:-1, 1]
        cart.Sendrecv(self.col_send, dest=self.west, sendtag=4,
                      recvbuf=self.col_recv, source=self.east, recvtag=4)
        u[1:-1, -1] = self.col_recv

    def step(self):
        self.exchange()
        u = self.u
        u[1:-1, 1:-1] = 0.2 * (u[1:-1, 1:-1] + u[:-2, 1:-1] + u[2:, 1:-1]
                               + u[1:-1, :-2] + u[1:-1, 2:])

    def global_mass(self):
        return self.cart.allreduce(math.fsum(self.u[1:-1, 1:-1].ravel()), op=MPI.SUM)


def main():
    world = MPI.COMM_WORLD
    common.banner(world, f"Lab 3.3 2D halo stencil, -np {world.Get_size()}")
    g = HaloGrid(world)
    nbrs = g.cart.gather(g.neighbour_report(), root=0)
    world_ranks = g.cart.gather(world.Get_rank(), root=0)
    masses = {}
    t0 = MPI.Wtime()
    for it in range(STEPS + 1):
        if it in CHECKPOINTS:
            masses[it] = g.global_mass()
        if it < STEPS:
            g.step()
    elapsed = g.cart.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    stats = g.cart.gather((g.u[1:-1, 1:-1].min(), g.u[1:-1, 1:-1].max()), root=0)

    if g.rank != 0:
        return
    print(f"Cartesian grid dims={g.dims}, periods=[True, True], reorder=True, "
          f"local interior {NX}x{NY} + halo -> {(NX + 2, NY + 2)}")
    print(f"{'cart':>4} {'world':>5} {'coords':>8}  {'N':>3} {'S':>3} {'W':>3} {'E':>3}  coords check")
    for (r, coords, nb, ok), wr in sorted(zip(nbrs, world_ranks)):
        print(f"{r:>4} {wr:>5} {str(coords):>8}  {nb['N']:>3} {nb['S']:>3} {nb['W']:>3} "
              f"{nb['E']:>3}  {ok}")
    print(f"all neighbour coordinates consistent with periodic torus: {all(n[3] for n in nbrs)}")
    m0 = masses[0]
    print(f"{STEPS} Jacobi-style 5-point steps in {elapsed:.3f} s; "
          f"global min/max after: {min(s[0] for s in stats):.6f} / {max(s[1] for s in stats):.6f}")
    for it in CHECKPOINTS:
        drift = masses[it] - m0
        rel = abs(drift) / abs(m0)
        print(f"  step {it:>3}: global mass = {masses[it]:.10f}  drift = {drift:+.3e} "
              f"(relative {rel:.2e})")
        assert rel < REL_TOL, f"mass not conserved at step {it}"
    print(f"conservation PASS: |drift| / mass < {REL_TOL:g} at steps {CHECKPOINTS}")


if __name__ == "__main__":
    main()
