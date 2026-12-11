"""Lab 1.2 - Eager Limit Threshold & The Synchronous Deadlock Trap.

Run (driver, NOT under mpirun - it launches `mpirun -np 2` itself per probe):
      python3 lab02_eager_probe.py
Child modes used by the driver:
      mpirun -np 2 python3 lab02_eager_probe.py --probe N
      mpirun -np 2 python3 lab02_eager_probe.py --sendrecv

ANALYSIS
    Method: every probe is a fresh `mpirun -np 2` in which both ranks call the
    blocking `comm.Send` before `comm.Recv`. A 2-second watchdog thread (no MPI
    calls) prints DEADLOCK and `os._exit(3)` if Send has not returned in time.
    Phase A runs a binary search on k (N = 2^k, k = 4..20): 2^8 elements complete
    and 2^9 deadlock. Phase B runs a binary search on N inside (256, 512].
    Phase C re-runs both sides of the boundary, and both results reproduce.

    Result: 502 int64 = 4016 bytes still complete; 503 int64 = 4024 bytes
    deadlock. `ompi_info` gives `btl_sm_eager_limit = 4096` bytes, and that
    limit *includes the protocol header*. So the ob1 PML match header plus
    mpi4py's buffer framing take 4096 - 4016 = 80 bytes or less, and more than
    4096 - 4024 = 72 bytes. A payload of 4016 bytes still fits in one eager
    fragment: Send copies it into the peer's shared-memory FIFO and returns
    before any Recv is posted. From 4024 bytes upwards, ob1 switches to
    rendezvous. Send pushes only the first fragment and waits for the receiver's
    match/ACK, which never comes because the receiver is itself blocked in Send.
    That is a circular wait, i.e. a deadlock. This boundary belongs to this
    installation's sm BTL (Open MPI 5.0.11 on macOS). Another MPI library, a
    network BTL or a different MCA setting would move it.

    Fix: `comm.Sendrecv` posts the receive and the send as one operation, so the
    library can progress both directions and no ordering dependency is left.
    All 17 sizes from 128 B to 8 MiB completed. For each size, the SHA-256 of the
    received buffer equals SHA-256(full(N, S + peer)) on both ranks.

CAPTURED OUTPUT (logs/lab02.txt, produced by ./run_all.sh)
    $ python3 lab02_eager_probe.py
    === Lab 1.2 eager-limit probe (driver) ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 driver_pid=96605
    Phase A: binary search over k in [4, 20], N = 2^k
      probe N=      16 (     128 B): completes  | OK rank=1 pid=96608 N=16 bytes=128 t=265.7us data_ok=True
      probe N= 1048576 ( 8388608 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=0 pid=96610 N=1048576 bytes=8388608
      probe N=    4096 (   32768 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=1 pid=96620 N=4096 bytes=32768
      probe N=     256 (    2048 B): completes  | OK rank=1 pid=96624 N=256 bytes=2048 t=10246.8us data_ok=True
      probe N=    1024 (    8192 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=1 pid=96627 N=1024 bytes=8192
      probe N=     512 (    4096 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=0 pid=96667 N=512 bytes=4096
    -> N=2^8 completes, N=2^9 deadlocks
    Phase B: binary search on N between 2^lo and 2^hi (8-byte steps)
      probe N=     384 (    3072 B): completes  | OK rank=1 pid=96671 N=384 bytes=3072 t=127.5us data_ok=True
      probe N=     448 (    3584 B): completes  | OK rank=0 pid=96673 N=448 bytes=3584 t=122.5us data_ok=True
      probe N=     480 (    3840 B): completes  | OK rank=0 pid=96676 N=480 bytes=3840 t=97.5us data_ok=True
      probe N=     496 (    3968 B): completes  | OK rank=0 pid=96679 N=496 bytes=3968 t=87.6us data_ok=True
      probe N=     504 (    4032 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=1 pid=96683 N=504 bytes=4032
      probe N=     500 (    4000 B): completes  | OK rank=0 pid=96685 N=500 bytes=4000 t=23374.6us data_ok=True
      probe N=     502 (    4016 B): completes  | OK rank=0 pid=96688 N=502 bytes=4016 t=3079.3us data_ok=True
      probe N=     503 (    4024 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=0 pid=96693 N=503 bytes=4024
    Phase C: re-check both sides of the boundary
      probe N=     502 (    4016 B): completes  | OK rank=0 pid=96696 N=502 bytes=4016 t=316.8us data_ok=True
      probe N=     503 (    4024 B): DEADLOCK (watchdog 2 s)  | DEADLOCK rank=0 pid=96699 N=503 bytes=4024
    RESULT: largest completing payload = 502 int64 = 4016 bytes; smallest deadlocking payload = 503 int64 = 4024 bytes; boundary reproducible: True; probes run: 16

    Phase D: fixed version with comm.Sendrecv for k = 4..20
    === Lab 1.2 Sendrecv fix ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=2 MPI=Open MPI v5.0.11
    PIDs: r0=96702, r1=96703
      k        N     bytes sha256(r0 recv)[:16] sha256(r1 recv)[:16] verified
      4       16       128 eb354eaa11732723     4d0c5ef40f9aa8d5     True
      5       32       256 b58103627ff16e50     88557d3f92568050     True
      6       64       512 9c6995d631776b4c     a62b5ba3b9c64d47     True
      7      128      1024 f03b1e45696ae4d3     08d6c79bea5d51b0     True
      8      256      2048 161b5113735f47a7     a506a8b3f437949d     True
      9      512      4096 ddc89ac196bc4190     3f5fb78ad12e9cc9     True
     10     1024      8192 91e7d7b45622c71a     6e4e8d8a1052eb32     True
     11     2048     16384 8bd61d8b69e9bc47     3108ec34f2d7a9c6     True
     12     4096     32768 28801fe8b8b23b8b     7fd55a99acf8ffef     True
     13     8192     65536 0faff7a5f988bb1b     957dab7d5d6b3ee5     True
     14    16384    131072 45ee73b433e1b2e3     dd74b90b1e60edc6     True
     15    32768    262144 eff870a03410d9ba     a68ff51230805b65     True
     16    65536    524288 91920d3bd4d10ff9     00d1bd87dd163d20     True
     17   131072   1048576 9ce1a08f3077ddd5     4440a02158e0502f     True
     18   262144   2097152 fc926fbe24e129c3     3f3f7c6481832f74     True
     19   524288   4194304 47ef51075c30c062     71e200737104c02e     True
     20  1048576   8388608 e081fae0be0ad296     5abba31b23042e10     True
    Sendrecv: all 17 sizes exchanged without deadlock, checksums == sha256(full(N, S+peer)): True
    [exit code 0]
"""
import os
import subprocess
import sys
import threading
import time

K_MIN, K_MAX = 4, 20
STEP_TIMEOUT_S = 2.0          # watchdog per step, as required by the workbook
LAUNCH_TIMEOUT_S = 30.0       # hard safety net around mpirun itself
DEADLOCK_EXIT = 3
TAG = 10
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- children
def child_probe(n_elems):
    """Both ranks call blocking Send BEFORE Recv. Hangs above the eager limit."""
    import numpy as np
    import mpilab_common as common
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, peer = comm.Get_rank(), 1 - comm.Get_rank()
    sendbuf = np.full(n_elems, common.S + rank, dtype=np.int64)
    recvbuf = np.empty(n_elems, dtype=np.int64)
    comm.Barrier()

    def on_timeout():
        print(f"DEADLOCK rank={rank} pid={os.getpid()} N={n_elems} "
              f"bytes={sendbuf.nbytes}", flush=True)
        os._exit(DEADLOCK_EXIT)

    watchdog = threading.Timer(STEP_TIMEOUT_S, on_timeout)
    watchdog.start()
    t0 = time.perf_counter()
    comm.Send(sendbuf, dest=peer, tag=TAG)
    comm.Recv(recvbuf, source=peer, tag=TAG)
    watchdog.cancel()
    ok = bool((recvbuf == common.S + peer).all())
    print(f"OK rank={rank} pid={os.getpid()} N={n_elems} bytes={sendbuf.nbytes} "
          f"t={1e6 * (time.perf_counter() - t0):.1f}us data_ok={ok}", flush=True)


def child_sendrecv():
    """Deadlock-free exchange with Sendrecv + SHA-256 integrity check."""
    import numpy as np
    import mpilab_common as common
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    common.banner(comm, "Lab 1.2 Sendrecv fix")
    rank, peer = comm.Get_rank(), 1 - comm.Get_rank()
    lines = []
    for k in range(K_MIN, K_MAX + 1):
        n = 2 ** k
        sendbuf = np.full(n, common.S + rank, dtype=np.int64)
        recvbuf = np.empty(n, dtype=np.int64)
        comm.Sendrecv(sendbuf, dest=peer, sendtag=TAG,
                      recvbuf=recvbuf, source=peer, recvtag=TAG)
        got = common.sha256_of(recvbuf)
        want = common.sha256_of(np.full(n, common.S + peer, dtype=np.int64))
        lines.append((k, n, n * 8, got[:16], got == want))
    rows = comm.gather(lines, root=0)
    if rank != 0:
        return
    print(f"{'k':>3} {'N':>8} {'bytes':>9} {'sha256(r0 recv)[:16]':<20} "
          f"{'sha256(r1 recv)[:16]':<20} verified")
    all_ok = True
    for a, b in zip(rows[0], rows[1]):
        ok = a[4] and b[4]
        all_ok &= ok
        print(f"{a[0]:>3} {a[1]:>8} {a[2]:>9} {a[3]:<20} {b[3]:<20} {ok}")
    print(f"Sendrecv: all {len(rows[0])} sizes exchanged without deadlock, "
          f"checksums == sha256(full(N, S+peer)): {all_ok}")


# ------------------------------------------------------------------- driver
def run_probe(n_elems):
    """Return True if Send/Send/Recv/Recv completed, False if it deadlocked."""
    cmd = ["mpirun", "-np", "2", sys.executable, __file__, "--probe", str(n_elems)]
    try:
        res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                             timeout=LAUNCH_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, "launcher timeout"
    out = res.stdout + res.stderr
    if "DEADLOCK" in out:
        return False, out.splitlines()[0]
    if res.returncode == 0 and out.count("OK ") == 2:
        return True, [ln for ln in out.splitlines() if ln.startswith("OK")][0]
    raise RuntimeError(f"unexpected probe result rc={res.returncode}: {out}")


def probe_logged(n_elems, log):
    ok, detail = run_probe(n_elems)
    log.append((n_elems, ok))
    print(f"  probe N={n_elems:>8} ({n_elems * 8:>8} B): "
          f"{'completes' if ok else 'DEADLOCK (watchdog 2 s)'}  | {detail}", flush=True)
    return ok


def driver():
    from machine_seed import HOST, S, USER
    print("=== Lab 1.2 eager-limit probe (driver) ===")
    print(f"user={USER} host={HOST} S={S} driver_pid={os.getpid()}")
    log = []

    print(f"Phase A: binary search over k in [{K_MIN}, {K_MAX}], N = 2^k")
    if not probe_logged(2 ** K_MIN, log):
        print("even the smallest message deadlocks - no eager protocol at all")
        return
    if probe_logged(2 ** K_MAX, log):
        print("no deadlock up to 2^20 elements - eager limit above 8 MiB")
        return
    lo, hi = K_MIN, K_MAX                 # 2^lo completes, 2^hi deadlocks
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if probe_logged(2 ** mid, log):
            lo = mid
        else:
            hi = mid
    print(f"-> N=2^{lo} completes, N=2^{hi} deadlocks")

    print("Phase B: binary search on N between 2^lo and 2^hi (8-byte steps)")
    n_lo, n_hi = 2 ** lo, 2 ** hi
    while n_hi - n_lo > 1:
        mid = (n_lo + n_hi) // 2
        if probe_logged(mid, log):
            n_lo = mid
        else:
            n_hi = mid
    print("Phase C: re-check both sides of the boundary")
    stable = probe_logged(n_lo, log) and not probe_logged(n_hi, log)
    print(f"RESULT: largest completing payload = {n_lo} int64 = {n_lo * 8} bytes; "
          f"smallest deadlocking payload = {n_hi} int64 = {n_hi * 8} bytes; "
          f"boundary reproducible: {stable}; probes run: {len(log)}")

    print("\nPhase D: fixed version with comm.Sendrecv for k = 4..20")
    res = subprocess.run(["mpirun", "-np", "2", sys.executable, __file__, "--sendrecv"],
                         cwd=HERE, capture_output=True, text=True,
                         timeout=LAUNCH_TIMEOUT_S * 4)
    print(res.stdout + res.stderr, end="")
    if res.returncode != 0:
        raise SystemExit(res.returncode)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe":
        child_probe(int(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--sendrecv":
        child_sendrecv()
    else:
        driver()
