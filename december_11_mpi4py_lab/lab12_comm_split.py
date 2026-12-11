"""Lab 4.2 - Communicator Splitting & Hierarchical Aggregation.

Run:  mpirun -np 8 python3 lab12_comm_split.py

ANALYSIS
    Split(color = rank % 2, key = rank) creates two sub-communicators,
    {0, 2, 4, 6} and {1, 3, 5, 7}. Using key = rank keeps world order inside
    each, so sub_rank = rank // 2. Split_type(COMM_TYPE_SHARED) puts all 8 ranks
    in one shared-memory communicator (shm_size 8, shm_rank == world rank),
    because everything runs on a single node. On a multi-node cluster this is
    the per-node communicator used for the node level of a two-level collective.

    Exscan: each rank's 500-element int64 vector (seed S + world_rank) is
    summed element-wise with all lower-ranked members of its colour. sub_rank 0's
    output is undefined by the MPI standard, so it is set to 0 explicitly. The
    sum(Exscan) column equals the serial exclusive prefix of sum(local) for both
    colours (e.g. odd group: 0, 251807, 496448, 743999).

    Inter-communicator: sub_comm.Create_intercomm(local_leader=0, peer_comm=WORLD,
    remote_leader = world rank of the other colour's leader (0 <-> 1)). It
    reports is_inter = True, local size 4, remote size 4. Only the two leaders
    exchange their group totals with Sendrecv over the intercomm (dest/source 0
    = the remote leader); each leader then Bcasts the remote total inside its
    group. Inter-group checksum = SHA-256(even total + odd total) =
    39f1b1ff16e5e053 on all 8 ranks. It equals a flat COMM_WORLD Allreduce of
    the same vectors: 987899 + 990764 = 1978663.

CAPTURED OUTPUT (logs/lab12.txt, produced by ./run_all.sh)
    $ mpirun -np 8 python3 lab12_comm_split.py
    === Lab 4.2 Split / Split_type / Exscan / Intercomm ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=8 MPI=Open MPI v5.0.11
    PIDs: r0=96811, r1=96812, r2=96813, r3=96814, r4=96815, r5=96816, r6=96817, r7=96818
    local vectors: 500 int64 in [0, 1000), seeded with S + world_rank
    world color  sub  shm shm_sz sum(local) sum(Exscan)  grp total remote tot  inter checksum   ok
        0     0    0    0      8     243769           0     987899     990764  39f1b1ff16e5e053 True
        1     1    0    1      8     251807           0     990764     987899  39f1b1ff16e5e053 True
        2     0    1    2      8     243953      243769     987899     990764  39f1b1ff16e5e053 True
        3     1    1    3      8     244641      251807     990764     987899  39f1b1ff16e5e053 True
        4     0    2    4      8     263936      487722     987899     990764  39f1b1ff16e5e053 True
        5     1    2    5      8     247551      496448     990764     987899  39f1b1ff16e5e053 True
        6     0    3    6      8     236241      751658     987899     990764  39f1b1ff16e5e053 True
        7     1    3    7      8     246765      743999     990764     987899  39f1b1ff16e5e053 True
    Exscan prefix == serial exclusive prefix within each colour: True
    intercomm (is_inter, local size, remote size) per rank: [(True, 4, 4)]
    all ranks agree on inter-group checksum: True (39f1b1ff16e5e053); equals flat world Allreduce: True
    even total 987899 + odd total 990764 = 1978663
    [exit code 0]
"""
import mpilab_common as common
import numpy as np
from mpi4py import MPI

VEC_LEN = 500
INTER_TAG = 12


def local_vector(world_rank):
    return np.random.default_rng(common.S + world_rank).integers(0, 1000, VEC_LEN, dtype=np.int64)


def exclusive_prefix(sub_comm, vec):
    prefix = np.zeros_like(vec)
    sub_comm.Exscan(vec, prefix, op=MPI.SUM)
    if sub_comm.Get_rank() == 0:          # MPI leaves rank 0's Exscan output undefined
        prefix[:] = 0
    return prefix


def exchange_group_totals(comm, sub_comm, color, group_total):
    """Leaders of the even / odd groups swap totals through an inter-communicator."""
    remote_leader = 1 - color              # world rank of the other group's sub_rank 0
    inter = sub_comm.Create_intercomm(0, comm, remote_leader, INTER_TAG)
    remote_total = np.empty_like(group_total)
    if sub_comm.Get_rank() == 0:
        inter.Sendrecv(group_total, dest=0, sendtag=INTER_TAG,
                       recvbuf=remote_total, source=0, recvtag=INTER_TAG)
    sub_comm.Bcast(remote_total, root=0)
    info = (inter.Is_inter(), inter.Get_size(), inter.Get_remote_size())
    inter.Free()
    return remote_total, info


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.banner(comm, "Lab 4.2 Split / Split_type / Exscan / Intercomm")

    color = rank % 2
    sub_comm = comm.Split(color, key=rank)
    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    sub_rank, shm_rank = sub_comm.Get_rank(), shm_comm.Get_rank()

    vec = local_vector(rank)
    prefix = exclusive_prefix(sub_comm, vec)
    group_total = np.empty_like(vec)
    sub_comm.Allreduce(vec, group_total, op=MPI.SUM)
    remote_total, inter_info = exchange_group_totals(comm, sub_comm, color, group_total)

    combined = group_total + remote_total
    checksum = common.sha256_of(combined)[:16]
    direct = np.empty_like(vec)
    comm.Allreduce(vec, direct, op=MPI.SUM)               # flat reference
    ok = bool(np.array_equal(combined, direct))

    row = (rank, color, sub_rank, shm_rank, shm_comm.Get_size(), int(vec.sum()),
           int(prefix.sum()), int(group_total.sum()), int(remote_total.sum()), checksum, ok)
    rows = comm.gather(row, root=0)
    vecs = comm.gather(vec, root=0)
    infos = comm.gather(inter_info, root=0)
    for c in (sub_comm, shm_comm):
        c.Free()
    if rank != 0:
        return

    print(f"local vectors: {VEC_LEN} int64 in [0, 1000), seeded with S + world_rank")
    print(f"{'world':>5} {'color':>5} {'sub':>4} {'shm':>4} {'shm_sz':>6} {'sum(local)':>10} "
          f"{'sum(Exscan)':>11} {'grp total':>10} {'remote tot':>10}  {'inter checksum':<16} ok")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>5} {r[2]:>4} {r[3]:>4} {r[4]:>6} {r[5]:>10} {r[6]:>11} "
              f"{r[7]:>10} {r[8]:>10}  {r[9]:<16} {r[10]}")
    # verify Exscan against a serial exclusive prefix per colour group
    exscan_ok = True
    for color in (0, 1):
        members = [r for r in range(len(vecs)) if r % 2 == color]
        running = 0
        for w in members:
            exscan_ok &= rows[w][6] == running
            running += int(vecs[w].sum())
    print(f"Exscan prefix == serial exclusive prefix within each colour: {exscan_ok}")
    print(f"intercomm (is_inter, local size, remote size) per rank: {sorted(set(infos))}")
    print(f"all ranks agree on inter-group checksum: {len({r[9] for r in rows}) == 1} "
          f"({rows[0][9]}); equals flat world Allreduce: {all(r[10] for r in rows)}")
    print(f"even total {rows[0][7]} + odd total {rows[1][7]} = {rows[0][7] + rows[1][7]}")


if __name__ == "__main__":
    main()
