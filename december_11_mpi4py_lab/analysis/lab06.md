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
