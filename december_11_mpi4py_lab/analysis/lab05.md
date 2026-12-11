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
