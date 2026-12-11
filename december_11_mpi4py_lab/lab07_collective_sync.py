"""Lab 2.3 - Collective Divergence & Conditional Barrier Deadlock.

Run (driver, NOT under mpirun - it launches -np 4 itself):
      python3 lab07_collective_sync.py
Child modes:  mpirun -np 4 python3 lab07_collective_sync.py --faulty | --fixed

ANALYSIS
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

CAPTURED OUTPUT (logs/lab07.txt, produced by ./run_all.sh)
    $ python3 lab07_collective_sync.py
    === Lab 2.3 driver: S=2968571781, -np 4, tol=0.05, iterations 1..499 ===
    Analytic first-exit iteration per rank (res = |sin(S + rank*it)| < 0.05):
      rank 0: never   (rank 0 residual is constant |sin(S)| = 0.732138)
      rank 1: 4
      rank 2: 2
      rank 3: 61
    -> predicted divergence: rank 2 leaves at it=2, the others enter allreduce #2 with only 3 of 4 participants

    FAULTY run (3 s watchdog per rank):
      rank 0 pid=96765: HUNG 3 s in allreduce at it=2
      rank 1 pid=96766: HUNG 3 s in allreduce at it=2
      rank 2 pid=96767: EXITS loop at it=2 (res=0.036944 < 0.05) after 1 allreduce calls
      rank 2 pid=96767: HUNG 3 s in MPI_Finalize (after leaving the loop) at it=2
      rank 3 pid=96768: HUNG 3 s in allreduce at it=2
      mpirun exit code 4 (hang reproduced)
    === Lab 2.3 synchronized termination ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=4 MPI=Open MPI v5.0.11
    PIDs: r0=96770, r1=96771, r2=96772, r3=96773

    Protocol MPI.LOR  (any rank converged -> all stop)
      it=  1: r0=0.73214 r1=0.17760 r2=0.92405 r3=0.82094 | global=0.177598 stop=False
      it=  2: r0=0.73214 r1=0.92405 r2=0.03694 r3=0.89330 | global=0.036944 stop=True
      -> CONVERGED at iteration 2, global residual 0.036944; stop iteration on every rank: [2, 2, 2, 2] (all equal: True)

    Protocol MPI.LAND / global MAX residual (all ranks converged)
      it=  1: r0=0.73214 r1=0.17760 r2=0.92405 r3=0.82094 | global=0.924051 stop=False
      it=  2: r0=0.73214 r1=0.92405 r2=0.03694 r3=0.89330 | global=0.924051 stop=False
      it=  3: r0=0.73214 r1=0.82094 r2=0.89330 r3=0.94779 | global=0.947790 stop=False
      -> NOT converged (loop bound reached, no hang) at iteration 499, global residual 0.972255; stop iteration on every rank: [499, 499, 499, 499] (all equal: True)
    [exit code 0]
"""
import os
import subprocess
import sys
import threading

import numpy as np
from machine_seed import S

MAX_IT = 500          # range(1, 500) -> iterations 1..499, as in the snippet
TOL = 0.05
HANG_WATCHDOG_S = 3.0
NP = 4
HERE = os.path.dirname(os.path.abspath(__file__))


def residual(rank, it):
    return abs(np.sin(S + rank * it))


def predicted_exit(rank):
    """First iteration where this rank's own residual drops below TOL (None = never)."""
    return next((it for it in range(1, MAX_IT) if residual(rank, it) < TOL), None)


# ---------------------------------------------------------------- children
def child_faulty():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    state = {"it": 0, "where": "start"}

    def on_hang():
        print(f"  rank {rank} pid={os.getpid()}: HUNG {HANG_WATCHDOG_S:.0f} s in "
              f"{state['where']} at it={state['it']}", flush=True)
        os._exit(4)

    watchdog = threading.Timer(HANG_WATCHDOG_S, on_hang)
    watchdog.start()
    for it in range(1, MAX_IT):                      # FAULTY SNIPPET (instrumented)
        state["it"] = it
        res = abs(np.sin(S + rank * it))
        if res < TOL:
            print(f"  rank {rank} pid={os.getpid()}: EXITS loop at it={it} "
                  f"(res={res:.6f} < {TOL}) after {it - 1} allreduce calls", flush=True)
            break
        state["where"] = "allreduce"
        global_max = comm.allreduce(res, op=MPI.MAX)
        state["where"] = "loop body"
    state["where"] = "MPI_Finalize (after leaving the loop)"
    comm.Barrier()        # stands in for the next collective / Finalize
    watchdog.cancel()
    print(f"  rank {rank}: finished normally, last global_max={global_max}", flush=True)


def synchronized(comm, rank, rule):
    """Every rank takes the same decision each iteration -> no divergence."""
    from mpi4py import MPI
    trace = []
    for it in range(1, MAX_IT):
        res = residual(rank, it)
        if rule == "LOR":
            # stop as soon as ANY rank has converged (the snippet's intent, made collective)
            stop = comm.allreduce(res < TOL, op=MPI.LOR)
            g_res = comm.allreduce(res, op=MPI.MIN)
        else:
            # stop only when ALL ranks are below TOL  <=>  global max residual < TOL
            g_res = comm.allreduce(res, op=MPI.MAX)
            stop = comm.allreduce(res < TOL, op=MPI.LAND)
            assert stop == (g_res < TOL)
        all_res = comm.gather(res, root=0)
        if it <= 3 or stop:
            trace.append((it, all_res, g_res, stop))
        if stop:
            return it, g_res, True, trace
    return MAX_IT - 1, g_res, False, trace


def child_fixed():
    import mpilab_common as common
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.banner(comm, "Lab 2.3 synchronized termination")
    for rule, label in (("LOR", "MPI.LOR  (any rank converged -> all stop)"),
                        ("LAND", "MPI.LAND / global MAX residual (all ranks converged)")):
        it, g_res, converged, trace = synchronized(comm, rank, rule)
        iters = comm.allgather(it)                   # proof: identical on every rank
        if rank != 0:
            continue
        print(f"\nProtocol {label}")
        for t, all_res, g, stop in trace:
            vals = " ".join(f"r{r}={v:.5f}" for r, v in enumerate(all_res))
            print(f"  it={t:3d}: {vals} | global={g:.6f} stop={stop}")
        state = "CONVERGED" if converged else "NOT converged (loop bound reached, no hang)"
        print(f"  -> {state} at iteration {it}, global residual {g_res:.6f}; "
              f"stop iteration on every rank: {iters} (all equal: {len(set(iters)) == 1})")


# ------------------------------------------------------------------ driver
def launch(mode):
    cmd = ["mpirun", "-np", str(NP), sys.executable, __file__, mode]
    res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=120)
    return res.returncode, res.stdout


def main():
    print(f"=== Lab 2.3 driver: S={S}, -np {NP}, tol={TOL}, iterations 1..{MAX_IT - 1} ===")
    print("Analytic first-exit iteration per rank (res = |sin(S + rank*it)| < 0.05):")
    exits = {r: predicted_exit(r) for r in range(NP)}
    for r in range(NP):
        print(f"  rank {r}: {exits[r] if exits[r] else 'never'}"
              + (f"   (rank 0 residual is constant |sin(S)| = {residual(0, 1):.6f})" if r == 0 else ""))
    first = min((it, r) for r, it in exits.items() if it)
    print(f"-> predicted divergence: rank {first[1]} leaves at it={first[0]}, the others "
          f"enter allreduce #{first[0]} with only {NP - 1} of {NP} participants")

    print("\nFAULTY run (3 s watchdog per rank):")
    rc, out = launch("--faulty")
    print("\n".join(sorted(out.splitlines())))
    print(f"  mpirun exit code {rc} ({'hang reproduced' if 'HUNG' in out else 'no hang'})")

    rc, out = launch("--fixed")
    print(out, end="")
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--faulty":
        child_faulty()
    elif len(sys.argv) > 1 and sys.argv[1] == "--fixed":
        child_fixed()
    else:
        main()
