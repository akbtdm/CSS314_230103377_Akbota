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
