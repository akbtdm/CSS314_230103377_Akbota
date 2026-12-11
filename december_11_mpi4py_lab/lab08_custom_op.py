"""Lab 3.1 - Custom MPI Reduction Operator (Top-K Distributed Merge).

Run:  mpirun -np 6 python3 lab08_custom_op.py

ANALYSIS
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

CAPTURED OUTPUT (logs/lab08.txt, produced by ./run_all.sh)
    $ mpirun -np 6 python3 lab08_custom_op.py
    === Lab 3.1 custom MPI.Op top-12 ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=6 MPI=Open MPI v5.0.11
    PIDs: r0=96775, r1=96776, r2=96777, r3=96778, r4=96779, r5=96780
    6 ranks x 50000 floats = 300000 values; seeds S + rank*7919 = [2968571781, 2968579700, 2968587619, 2968595538, 2968603457, 2968611376]
    custom op called per rank during Reduce: [2, 2, 1, 0, 0, 0] (total 5 merges)
    commutative=True, associative=True (spot check)
     #      Reduce(custom op)           central sort match
     1    0.99999719980373580    0.99999719980373580 True
     2    0.99998942781600297    0.99998942781600297 True
     3    0.99998802867801007    0.99998802867801007 True
     4    0.99998768130659643    0.99998768130659643 True
     5    0.99998359534682957    0.99998359534682957 True
     6    0.99998348570232598    0.99998348570232598 True
     7    0.99997992076974007    0.99997992076974007 True
     8    0.99997318300861726    0.99997318300861726 True
     9    0.99996985605915589    0.99996985605915589 True
    10    0.99996819884603749    0.99996819884603749 True
    11    0.99996808402537152    0.99996808402537152 True
    12    0.99996511327576176    0.99996511327576176 True
    top-12 identical to central sort of all 300000 values: True
    cleanup: op.Free() -> OP_NULL=True, datatype.Free() -> DATATYPE_NULL=True
    [exit code 0]
"""
import mpilab_common as common
import numpy as np
from mpi4py import MPI

K = 12
N_LOCAL = 50_000
CALLS = {"n": 0}


def top_k_unique(values, k=K):
    """Largest k unique values, sorted descending (padded with -inf if fewer)."""
    uniq = np.unique(values)[::-1][:k]
    if uniq.size < k:
        uniq = np.concatenate((uniq, np.full(k - uniq.size, -np.inf)))
    return np.ascontiguousarray(uniq)       # [::-1] is a negative-stride view


def merge_top_k(inmem, inoutmem, datatype):
    """MPI user function: inout <- top_k_unique(in U inout).

    The datatype is a committed contiguous block of K doubles, so one "element"
    of the reduction is a whole top-K list and MPI can never split it.
    """
    CALLS["n"] += 1
    n_items = len(inmem) // (8 * K)
    a = np.frombuffer(inmem, dtype=np.float64).reshape(n_items, K)
    b = np.frombuffer(inoutmem, dtype=np.float64).reshape(n_items, K)
    for i in range(n_items):
        b[i] = top_k_unique(np.concatenate((a[i], b[i])))


def check_algebra(rng):
    """Spot-check commutativity and associativity of the merge on random lists."""
    def merge(x, y):
        return top_k_unique(np.concatenate((x, y)))
    xs = [top_k_unique(rng.random(40)) for _ in range(3)]
    comm_ok = np.array_equal(merge(xs[0], xs[1]), merge(xs[1], xs[0]))
    assoc_ok = np.array_equal(merge(merge(xs[0], xs[1]), xs[2]),
                              merge(xs[0], merge(xs[1], xs[2])))
    return comm_ok, assoc_ok


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    common.banner(comm, "Lab 3.1 custom MPI.Op top-12")

    local = np.random.default_rng(common.S + rank * 7919).random(N_LOCAL)
    local_top = top_k_unique(local)

    topk_type = MPI.DOUBLE.Create_contiguous(K)
    topk_type.Commit()
    op = MPI.Op.Create(merge_top_k, commute=True)

    result = np.empty(K) if rank == 0 else None
    comm.Reduce([local_top, 1, topk_type], [result, 1, topk_type] if rank == 0 else None,
                op=op, root=0)
    calls = comm.gather(CALLS["n"], root=0)
    everything = comm.gather(local, root=0)          # central reference only

    op.Free()
    topk_type.Free()
    freed = (op == MPI.OP_NULL, topk_type == MPI.DATATYPE_NULL)

    if rank != 0:
        return
    allv = np.concatenate(everything)
    central = np.sort(np.unique(allv))[::-1][:K]
    print(f"{size} ranks x {N_LOCAL} floats = {allv.size} values; seeds S + rank*7919 = "
          f"{[common.S + r * 7919 for r in range(size)]}")
    print(f"custom op called per rank during Reduce: {calls} (total {sum(calls)} merges)")
    print(f"commutative={check_algebra(np.random.default_rng(common.S))[0]}, "
          f"associative={check_algebra(np.random.default_rng(common.S))[1]} (spot check)")
    print(f"{'#':>2} {'Reduce(custom op)':>22} {'central sort':>22} match")
    for i, (a, b) in enumerate(zip(result, central)):
        print(f"{i + 1:>2} {a:>22.17f} {b:>22.17f} {a == b}")
    match = bool(np.array_equal(result, central))
    print(f"top-{K} identical to central sort of all {allv.size} values: {match}")
    print(f"cleanup: op.Free() -> OP_NULL={freed[0]}, datatype.Free() -> DATATYPE_NULL={freed[1]}")
    assert match


if __name__ == "__main__":
    main()
