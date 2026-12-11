"""Lab 4.4 - Master-Worker Dynamic Task Pool with Poison-Pill Termination.

Run:  mpirun -np 6 python3 lab14_dynamic_pool.py

ANALYSIS
    Tasks: N_t = 10^12 + 571781 + 9973*t for t = 0..63, factorized by trial
    division up to sqrt of the remaining cofactor. Costs vary over 4 orders of
    magnitude: numbers with small factors finish in microseconds, while the 4
    primes in the range (t = 10, 26, 40, 62) need the full ~5e5 odd divisors up
    to 1e6, about 31-34 ms each.

    Scheduler: rank 0 seeds each of the 5 workers with one task (TAG_WORK = 1),
    then loops on probe(ANY_SOURCE, TAG_RESULT), records the result and its
    measured duration, and immediately sends that same worker the next task.
    After 64 results it sends TAG_STOP = 2 poison pills, and each worker returns
    its task count (they add up to 64). The pool runs 5 times; the median-wall
    round is reported.

    Load balance: task counts per worker are very uneven, [23, 7, 8, 11, 15].
    Worker 1 drew only cheap composites and processed 23 tasks, while worker 2
    took a 34.5 ms prime early and processed only 7. Busy time per worker still
    evens out at 0.053-0.080 s (max/mean = 1.29). That is the point of self-scheduling:
    the task counts are uneven, but the work is spread fairly evenly. The
    remaining imbalance comes from granularity: 4 tasks of 34 ms among 64 tasks
    with a total of about 0.3 s, so the wall time can never drop below one prime
    (34 ms) plus the tail.

    Speedup: serial baseline on rank 0 = 0.241 s (median of 5), pool wall =
    0.080 s, giving 3.0x on 5 workers (60% efficiency). Limits: (1) the
    granularity/critical path above; (2) only 4 P-cores - with rank 0
    busy-polling in probe and 5 workers, some workers run on E-cores, which is
    why the summed busy time (~0.31 s) is larger than the serial time; (3)
    per-task pickle send/recv latency is significant against tasks of a few ms.
    Every parallel factorization is identical to the serial one, and the
    product of the factors equals N_t for every task.

CAPTURED OUTPUT (logs/lab14.txt, produced by ./run_all.sh)
    $ mpirun -np 6 python3 lab14_dynamic_pool.py
    === Lab 4.4 dynamic task pool ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=6 MPI=Open MPI v5.0.11
    PIDs: r0=96825, r1=96826, r2=96827, r3=96828, r4=96829, r5=96830
    reporting the median-wall round of 5
    64 tasks: N_t = 10^12 + (S % 10^6) + t*9973, S % 10^6 = 571781, N_0 = 1000000571781, N_63 = 1000001200080
    task cost: min 0.00 ms, max 34.46 ms, ratio 8892x; primes found: 4
      heaviest t=10: 1000000671511 = 1000000671511 (34.5 ms on worker 2)
      heaviest t=40: 1000000970701 = 1000000970701 (32.2 ms on worker 4)
      heaviest t=26: 1000000831079 = 1000000831079 (31.9 ms on worker 5)
    worker     pid tasks   busy s  share   util
         1   96826    23    0.053  17.2%  66.7%
         2   96827     7    0.058  18.8%  72.8%
         3   96828     8    0.054  17.4%  67.4%
         4   96829    11    0.065  20.9%  81.0%
         5   96830    15    0.080  25.7%  99.8%
    load imbalance max/mean busy = 1.287; workers acknowledged STOP after [23, 7, 8, 11, 15] tasks
    first 12 completions (task, worker): [(2, 3), (0, 1), (3, 4), (4, 5), (1, 2), (9, 2), (6, 1), (11, 1), (5, 3), (12, 1), (14, 1), (15, 1)]
    pool wall per round: [0.0771, 0.0814, 0.074, 0.0799, 0.0821] s; serial per round: [0.2458, 0.2412, 0.2414, 0.2428, 0.2389] s (medians used)
    serial baseline (rank 0, same code): 0.241 s; parallel pool wall: 0.080 s
    speedup = 3.02x on 5 workers (efficiency 60%); results identical to serial: True; products == N_t: True
    [exit code 0]
"""
import math
import os
import time

import mpilab_common as common
from mpi4py import MPI

TAG_WORK, TAG_STOP, TAG_RESULT = 1, 2, 3
N_TASKS = 64
ROUNDS = 5             # whole pool repeated; the median-wall round is reported


def task_value(t):
    return 10**12 + (common.S % 10**6) + t * 9973


def factorize(n):
    """Trial division up to sqrt(remaining n); variable cost by construction."""
    factors, d = [], 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors.append(n)
    return factors


def run_task(t):
    n = task_value(t)
    t0 = time.perf_counter()
    f = factorize(n)
    return {"t": t, "n": n, "factors": f, "prime": len(f) == 1,
            "secs": time.perf_counter() - t0}


def worker(comm):
    status = MPI.Status()
    done = 0
    while True:
        t = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == TAG_STOP:
            return done
        res = run_task(t)
        res["pid"] = os.getpid()
        comm.send(res, dest=0, tag=TAG_RESULT)
        done += 1


def scheduler(comm):
    n_workers = comm.Get_size() - 1
    next_task, results, order = 0, {}, []
    t0 = MPI.Wtime()
    for w in range(1, n_workers + 1):                    # one task per worker to start
        if next_task < N_TASKS:
            comm.send(next_task, dest=w, tag=TAG_WORK)
            next_task += 1
    status = MPI.Status()
    while len(results) < N_TASKS:                        # event loop
        comm.probe(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status)
        src = status.Get_source()
        res = comm.recv(source=src, tag=TAG_RESULT)
        res["worker"] = src
        results[res["t"]] = res
        order.append((res["t"], src))
        if next_task < N_TASKS:
            comm.send(next_task, dest=src, tag=TAG_WORK)
            next_task += 1
    wall = MPI.Wtime() - t0
    for w in range(1, n_workers + 1):                    # poison pills
        comm.send(None, dest=w, tag=TAG_STOP)
    return results, order, wall


def report(results, order, wall, pills_ack, n_workers, walls):
    print(f"{N_TASKS} tasks: N_t = 10^12 + (S % 10^6) + t*9973, S % 10^6 = {common.S % 10**6}, "
          f"N_0 = {task_value(0)}, N_63 = {task_value(N_TASKS - 1)}")
    secs = [r["secs"] for r in results.values()]
    n_prime = sum(r["prime"] for r in results.values())
    print(f"task cost: min {min(secs) * 1e3:.2f} ms, max {max(secs) * 1e3:.2f} ms, "
          f"ratio {max(secs) / min(secs):.0f}x; primes found: {n_prime}")
    for t in sorted(results, key=lambda k: -results[k]["secs"])[:3]:
        r = results[t]
        print(f"  heaviest t={t}: {r['n']} = {' x '.join(map(str, r['factors']))} "
              f"({r['secs'] * 1e3:.1f} ms on worker {r['worker']})")
    print(f"{'worker':>6} {'pid':>7} {'tasks':>5} {'busy s':>8} {'share':>6} {'util':>6}")
    busy_all = sum(secs)
    for w in range(1, n_workers + 1):
        mine = [r for r in results.values() if r["worker"] == w]
        busy = sum(r["secs"] for r in mine)
        pid = mine[0]["pid"] if mine else "-"
        print(f"{w:>6} {pid:>7} {len(mine):>5} {busy:>8.3f} {100 * busy / busy_all:>5.1f}% "
              f"{100 * busy / wall:>5.1f}%")
    busy = [sum(r["secs"] for r in results.values() if r["worker"] == w)
            for w in range(1, n_workers + 1)]
    print(f"load imbalance max/mean busy = {max(busy) / (sum(busy) / len(busy)):.3f}; "
          f"workers acknowledged STOP after {pills_ack} tasks")
    print(f"first 12 completions (task, worker): {order[:12]}")

    serial_times = []
    for _ in range(ROUNDS):                              # serial baseline on rank 0
        t0 = time.perf_counter()
        serial = [run_task(t) for t in range(N_TASKS)]
        serial_times.append(time.perf_counter() - t0)
    t_serial = sorted(serial_times)[ROUNDS // 2]
    print(f"pool wall per round: {[round(w, 4) for w in walls]} s; "
          f"serial per round: {[round(t, 4) for t in serial_times]} s (medians used)")
    same = all(serial[t]["factors"] == results[t]["factors"] for t in range(N_TASKS))
    products_ok = all(math.prod(r["factors"]) == r["n"] for r in results.values())
    print(f"serial baseline (rank 0, same code): {t_serial:.3f} s; parallel pool wall: {wall:.3f} s")
    print(f"speedup = {t_serial / wall:.2f}x on {n_workers} workers "
          f"(efficiency {100 * t_serial / wall / n_workers:.0f}%); "
          f"results identical to serial: {same}; products == N_t: {products_ok}")


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.banner(comm, "Lab 4.4 dynamic task pool")
    rounds = []
    for _ in range(ROUNDS):
        if rank == 0:
            results, order, wall = scheduler(comm)
            acks = comm.gather(None, root=0)
            rounds.append((wall, results, order, acks[1:]))
        else:
            comm.gather(worker(comm), root=0)
    if rank == 0:
        walls = [r[0] for r in rounds]
        wall, results, order, acks = sorted(rounds, key=lambda r: r[0])[ROUNDS // 2]
        print(f"reporting the median-wall round of {ROUNDS}")
        report(results, order, wall, acks, comm.Get_size() - 1, walls)


if __name__ == "__main__":
    main()
