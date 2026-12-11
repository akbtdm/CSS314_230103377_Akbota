For my seed, rank 0's residual |sin(S + 0*it)| = |sin(S)| = 0.732138 is
constant, so rank 0 never converges on its own. First-exit iterations: rank 1
at it=4, rank 2 at it=2, rank 3 at it=61.

Divergence: at iteration 2, rank 2 has res = 0.036944 < 0.05 and breaks out
*before* its 2nd allreduce. Ranks 0, 1 and 3 enter allreduce #2, which needs
all 4 members, so they block forever ("HUNG 3 s in allreduce at it=2").
Rank 2 is stuck too, in the next collective (the Barrier standing in for
Finalize), because no one else ever reaches it. This matches the analytic
prediction exactly. A collective must be called by every rank of the
communicator the same number of times and in the same order, so a
rank-local `break` breaks that contract.

Fix: the decision to stop is itself made collectively, so every rank gets
the same answer in the same iteration:
* MPI.LOR (stop as soon as any rank is converged, which is what the snippet
  intended): all ranks stop together at iteration 2, global residual (MIN) =
  0.036944, stop iteration [2, 2, 2, 2].
* MPI.LAND / global MAX residual (stop only when all ranks are converged):
  for this seed it can never succeed, because rank 0 stays at 0.732. The
  loop runs to its bound (499) and ends cleanly with no hang (global MAX
  residual 0.972255 at it=499, stop iteration identical on all ranks). This
  shows the second protocol needs a max-iteration guard, which the loop
  bound provides.
