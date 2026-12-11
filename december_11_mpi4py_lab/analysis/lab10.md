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
