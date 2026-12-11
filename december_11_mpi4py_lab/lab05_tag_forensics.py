"""Lab 2.1 - Wildcard Tag Collision & Out-of-Order Envelope Matching.

Run:  mpirun -np 5 python3 lab05_tag_forensics.py

ANALYSIS
    Faulty pattern: rank 0 receives 8 messages with ANY_SOURCE + ANY_TAG and
    files them under (source, step). Each worker sends tag 1 and then tag 2 right
    away (small, eager messages), so whichever worker the scheduler runs first
    often gets both of its messages in before the other workers' phase-1
    messages. Typical arrival order: w1p1 w1p2 w4p1 w4p2 ... MPI only guarantees
    non-overtaking between the same (source, tag, comm) pair. It guarantees
    nothing about the order across different sources, and a wildcard tag removes
    even the phase separation.

    Measured frequency (20 trials): a phase-2 message arrived before another
    worker's phase-1 message in 10/20 trials in the logged run. Earlier runs gave
    19/20 and 20/20, so it is non-deterministic. In every such trial, at least
    one of the "step 0..3 = phase 1" slots held a phase-2 value. The (source,
    step) key does not record the tag, so the aggregation cannot even detect the
    corruption.

    Fix: rank 0 loops over phases. Inside a phase it calls
    `comm.probe(source=ANY_SOURCE, tag=phase)` and then `recv(source=src,
    tag=phase)` from the probed source. Phase-2 messages that arrive early just
    wait in the unexpected-message queue; they cannot match a phase-1 receive.
    Workers are unchanged and still send asynchronously. Result: 20/20 trials
    rebuilt exactly (results[(src, phase)] == S + src*100 + phase, all phase 1
    before phase 2), while several different worker orders were still seen inside
    phase 1, which shows that arrival within a phase is still dynamic.

CAPTURED OUTPUT (logs/lab05.txt, produced by ./run_all.sh)
    $ mpirun -np 5 python3 lab05_tag_forensics.py
    === Lab 2.1 tag forensics ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=5 MPI=Open MPI v5.0.11
    PIDs: r0=96719, r1=96720, r2=96721, r3=96722, r4=96723
    FAULTY collector, 20 trials, 4 workers x 2 phases (arrival order as received):
      trial  0: w3p1 w2p1 w3p2 w4p1 w2p2 w4p2 w1p1 w1p2 | P2-before-all-P1=True inversions=2 wrong-phase-steps=1
      trial  1: w2p1 w3p1 w1p1 w2p2 w3p2 w4p1 w4p2 w1p2 | P2-before-all-P1=True inversions=1 wrong-phase-steps=1
      trial  2: w2p1 w3p1 w4p1 w4p2 w1p1 w2p2 w3p2 w1p2 | P2-before-all-P1=True inversions=1 wrong-phase-steps=1
      trial  3: w4p1 w2p1 w4p2 w1p1 w2p2 w1p2 w3p1 w3p2 | P2-before-all-P1=True inversions=2 wrong-phase-steps=1
      trial  4: w4p1 w1p1 w4p2 w3p1 w1p2 w3p2 w2p1 w2p2 | P2-before-all-P1=True inversions=2 wrong-phase-steps=1
      trial  5: w1p1 w4p1 w4p2 w1p2 w3p1 w3p2 w2p1 w2p2 | P2-before-all-P1=True inversions=2 wrong-phase-steps=2
      trial  6: w1p1 w4p1 w3p1 w4p2 w1p2 w3p2 w2p1 w2p2 | P2-before-all-P1=True inversions=1 wrong-phase-steps=1
      trial  7: w4p1 w4p2 w1p1 w1p2 w2p1 w2p2 w3p1 w3p2 | P2-before-all-P1=True inversions=3 wrong-phase-steps=2
      trial  8: w1p1 w4p1 w4p2 w1p2 w2p1 w2p2 w3p1 w3p2 | P2-before-all-P1=True inversions=2 wrong-phase-steps=2
      trial  9: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 10: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 11: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 12: w2p1 w4p1 w3p1 w4p2 w1p1 w2p2 w1p2 w3p2 | P2-before-all-P1=True inversions=1 wrong-phase-steps=1
      trial 13: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 14: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 15: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 16: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 17: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 18: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
      trial 19: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | P2-before-all-P1=False inversions=0 wrong-phase-steps=0
    -> Phase 2 overtook a Phase 1 message of another worker in 10/20 trials (50%), 17 inverted phase-1 messages in total; step-aligned slots corrupted in 10/20 trials

    FIXED collector (probe(ANY_SOURCE, tag=phase) + recv(src, phase)), 20 trials:
      trial  0: w4p1 w3p1 w1p1 w2p1 w3p2 w4p2 w1p2 w2p2 | values ok=True phases in order=True
      trial  1: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | values ok=True phases in order=True
      trial  2: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | values ok=True phases in order=True
      trial  3: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | values ok=True phases in order=True
      trial  4: w1p1 w2p1 w4p1 w3p1 w4p2 w1p2 w2p2 w3p2 | values ok=True phases in order=True
      ... (15 more)
    -> 20/20 trials reconstructed deterministically (every value == S + src*100 + phase, all phase-1 before phase-2); 4 distinct worker orders seen inside phase 1 (async arrival kept)
    [exit code 0]
"""
import mpilab_common as common
from mpi4py import MPI

TRIALS = 20
PHASES = (1, 2)


def expected(src, phase):
    return common.S + src * 100 + phase


def worker_send(comm, rank):
    for phase in PHASES:                       # unchanged worker code from the snippet
        payload = (common.S + rank * 100 + phase)
        comm.send(payload, dest=0, tag=phase)


def faulty_collector(comm, n_msgs):
    """The FAULTY snippet + an arrival log (source, tag) for forensics."""
    results, arrivals = {}, []
    for step in range(n_msgs):
        status = MPI.Status()
        val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        results[(status.Get_source(), step)] = val
        arrivals.append((status.Get_source(), status.Get_tag(), val))
    return results, arrivals


def fixed_collector(comm, n_workers):
    """Strict phase barrier; any worker order inside a phase (probe + explicit tag)."""
    results, arrivals = {}, []
    for phase in PHASES:
        for _ in range(n_workers):
            status = MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=status)
            src = status.Get_source()
            val = comm.recv(source=src, tag=phase)
            results[(src, phase)] = val
            arrivals.append((src, phase, val))
    return results, arrivals


def analyse_faulty(arrivals, n_workers):
    """Count phase inversions and step-aligned aggregation corruption."""
    tags = [tag for _, tag, _ in arrivals]
    first_p2 = tags.index(2)
    # phase-1 messages from *other* workers that arrived after some phase-2 message
    inversions = sum(1 for i, (src, tag, _) in enumerate(arrivals)
                     if tag == 1 and any(t == 2 and s != src for s, t, _ in arrivals[:i]))
    # step-aligned consumer: steps 0..n_workers-1 are supposed to be phase 1
    wrong_phase_steps = sum(1 for step in range(n_workers) if tags[step] != 1)
    return first_p2 < n_workers, inversions, wrong_phase_steps


def run_trials(comm, rank, size, use_fixed):
    stats = []
    for trial in range(TRIALS):
        comm.Barrier()
        if rank == 0:
            if use_fixed:
                results, arrivals = fixed_collector(comm, size - 1)
                ok = all(results[(w, p)] == expected(w, p)
                         for w in range(1, size) for p in PHASES)
                order = [p for _, p, _ in arrivals]
                stats.append((trial, ok, order == sorted(order), arrivals))
            else:
                _, arrivals = faulty_collector(comm, 2 * (size - 1))
                stats.append((trial, *analyse_faulty(arrivals, size - 1), arrivals))
        else:
            worker_send(comm, rank)
        comm.Barrier()
    return stats


def fmt(arrivals):
    return " ".join(f"w{s}p{t}" for s, t, _ in arrivals)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    common.banner(comm, "Lab 2.1 tag forensics")
    faulty = run_trials(comm, rank, size, use_fixed=False)
    fixed = run_trials(comm, rank, size, use_fixed=True)
    if rank != 0:
        return
    print(f"FAULTY collector, {TRIALS} trials, {size - 1} workers x 2 phases "
          "(arrival order as received):")
    for trial, p2_early, inv, wrong, arr in faulty:
        print(f"  trial {trial:2d}: {fmt(arr)} | P2-before-all-P1={p2_early} "
              f"inversions={inv} wrong-phase-steps={wrong}")
    n_early = sum(1 for s in faulty if s[1])
    total_inv = sum(s[2] for s in faulty)
    print(f"-> Phase 2 overtook a Phase 1 message of another worker in "
          f"{n_early}/{TRIALS} trials ({100 * n_early / TRIALS:.0f}%), "
          f"{total_inv} inverted phase-1 messages in total; "
          f"step-aligned slots corrupted in {sum(1 for s in faulty if s[3])}/{TRIALS} trials")
    print(f"\nFIXED collector (probe(ANY_SOURCE, tag=phase) + recv(src, phase)), {TRIALS} trials:")
    for trial, ok, ordered, arr in fixed[:5]:
        print(f"  trial {trial:2d}: {fmt(arr)} | values ok={ok} phases in order={ordered}")
    print(f"  ... ({TRIALS - 5} more)")
    n_ok = sum(1 for s in fixed if s[1] and s[2])
    within = {tuple(s for s, p, _ in arr if p == 1) for _, _, _, arr in fixed}
    print(f"-> {n_ok}/{TRIALS} trials reconstructed deterministically "
          f"(every value == S + src*100 + phase, all phase-1 before phase-2); "
          f"{len(within)} distinct worker orders seen inside phase 1 (async arrival kept)")


if __name__ == "__main__":
    main()
