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
