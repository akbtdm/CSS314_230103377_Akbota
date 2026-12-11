Operator: `merge_top_k(in, inout)` builds the union of two top-12 lists and
keeps the 12 largest unique values in descending order. Union followed by
"take the K largest unique" is commutative (union is symmetric) and
associative (top-K of (top-K(A∪B) ∪ C) = top-K(A∪B∪C), because anything cut
from A∪B cannot be in the global top-K). The spot check in the output
confirms both.

MPI detail: MPI calls user ops element-wise, and an implementation may split
a reduction into segments. So the reduction unit is a committed contiguous
datatype of 12 doubles (MPI.DOUBLE.Create_contiguous(12)) with count = 1.
That makes one top-12 list a single, indivisible element. A plain count = 12
of MPI.DOUBLE would let the library hand the function arbitrary pieces of
the list.

Results: 6 ranks x 50,000 floats (seeds S + rank*7919). The op ran 5 times
in total (counts per rank [2, 2, 1, 0, 0, 0]), which is a binomial reduction
tree: P - 1 = 5 merges. Rank 0's reduced top-12 matches the central sort of
all 300,000 values bit for bit. Cleanup: op.Free() -> MPI.OP_NULL and
datatype.Free() -> MPI.DATATYPE_NULL, both before MPI finalizes.

Bug found on the way: `np.unique(x)[::-1]` is a negative-stride view, and
mpi4py rejected it ("dlpack: strides item is negative"). The fix is to
return np.ascontiguousarray(...). It is the same contiguity rule as in
lab03.
