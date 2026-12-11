"""Lab 3.2 - Parallel Monte Carlo Integration with Sub-Stream Independence.

Run:  mpirun -np 8 python3 lab09_mc_integral.py

ANALYSIS
    Streams: SeedSequence(S).spawn(8) gives children that share entropy = S and
    have spawn_key (0,)..(7,). Each child hashes (entropy, spawn_key) into its
    own PCG64 state, so the streams are statistically independent and still
    fully reproducible from S. Their first draws are clearly unrelated. Seeding
    with S + rank would give generators whose states differ by 1 in the seed,
    which legacy generators (e.g. MT19937 init, LCGs) can map to correlated
    sequences.

    Estimate (20,000,000 samples, 2.5 M per rank, single Allreduce of
    [n, sum f, sum f^2]):
      I_hat = 0.19765720, pooled sample variance of f = 0.02281351,
      standard error = 3.38e-05, 99% CI = [0.19757021, 0.19774420].
    The pooled variance comes from those sums:
    var = (sum f^2 - n*mean^2)/(n - 1).

    Independent check: a 12^5-node Gauss-Legendre rule (smooth integrand, so
    error far below 1e-6) gives 0.19766749. That is 0.30 standard errors from
    I_hat and inside the 99% CI. The spread of the 8 per-rank means (7.2e-5) has
    the size expected for independent streams (sqrt(var/n_rank) = 9.6e-5), with
    no sign of the duplicated streams that would come from seeding every rank
    with the same S.

CAPTURED OUTPUT (logs/lab09.txt, produced by ./run_all.sh)
    $ mpirun -np 8 python3 lab09_mc_integral.py
    === Lab 3.2 Monte Carlo 5D integral ===
    user=akbota host=MacBook-Pro-akbota.local S=2968571781 ranks=8 MPI=Open MPI v5.0.11
    PIDs: r0=96782, r1=96783, r2=96784, r3=96785, r4=96786, r5=96787, r6=96788, r7=96789
    SeedSequence(S).spawn(size) - per-rank child streams:
      rank 0: entropy=2968571781 spawn_key=(0,) first draws=[0.95183, 0.449207] local mean=0.197687
      rank 1: entropy=2968571781 spawn_key=(1,) first draws=[0.05716, 0.707612] local mean=0.197562
      rank 2: entropy=2968571781 spawn_key=(2,) first draws=[0.559051, 0.145357] local mean=0.197633
      rank 3: entropy=2968571781 spawn_key=(3,) first draws=[0.069516, 0.528595] local mean=0.197713
      rank 4: entropy=2968571781 spawn_key=(4,) first draws=[0.217802, 0.997888] local mean=0.197619
      rank 5: entropy=2968571781 spawn_key=(5,) first draws=[0.432531, 0.912] local mean=0.197568
      rank 6: entropy=2968571781 spawn_key=(6,) first draws=[0.494812, 0.198509] local mean=0.197751
      rank 7: entropy=2968571781 spawn_key=(7,) first draws=[0.898603, 0.933255] local mean=0.197725
    samples: 20,000,000 total (2,500,000 per rank x 8), slowest rank 0.12 s
    single Allreduce([n, sum f, sum f^2]) -> n=20000000, sum=3953144.079974, sumsq=1237637.583969
    I_hat           = 0.19765720
    pooled variance = 0.02281351  (std 0.151041)
    standard error  = 3.377e-05
    99% CI          = [0.19757021, 0.19774420]  (half-width 8.70e-05)
    sanity: Gauss-Legendre 12^5 reference = 0.19766749, |I_hat - ref| = 1.03e-05 = 0.30 SE, inside 99% CI: True
    between-rank std of local means = 7.209e-05 vs expected sqrt(var/n_rank) = 9.553e-05 (independent streams -> ratio ~1: 0.75)
    [exit code 0]
"""
import mpilab_common as common
import numpy as np
from mpi4py import MPI

SAMPLES_PER_RANK = 2_500_000
CHUNK = 250_000
DIM = 5
Z_99 = 2.5758293035489004        # two-sided 99% normal quantile
GL_POINTS = 12                   # Gauss-Legendre reference: 12^5 = 248,832 nodes


def integrand(x):
    """f(x) = exp(-|x|^2) * cos(x1*x2 + x3 - x4*x5), rows of x are points in [0,1]^5."""
    r2 = np.einsum("ij,ij->i", x, x)
    return np.exp(-r2) * np.cos(x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4])


def local_moments(rng):
    """[n, sum f, sum f^2] over this rank's stream, in chunks to bound memory."""
    n, s1, s2 = 0, 0.0, 0.0
    for start in range(0, SAMPLES_PER_RANK, CHUNK):
        m = min(CHUNK, SAMPLES_PER_RANK - start)
        f = integrand(rng.random((m, DIM)))
        n, s1, s2 = n + m, s1 + f.sum(), s2 + np.dot(f, f)
    return np.array([n, s1, s2], dtype=np.float64)


def gauss_legendre_reference():
    nodes, weights = np.polynomial.legendre.leggauss(GL_POINTS)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    grids = np.meshgrid(*([nodes] * DIM), indexing="ij")
    wgrid = np.ones_like(grids[0])
    for w in np.meshgrid(*([weights] * DIM), indexing="ij"):
        wgrid *= w
    pts = np.stack([g.ravel() for g in grids], axis=1)
    return float(np.dot(wgrid.ravel(), integrand(pts)))


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    common.banner(comm, "Lab 3.2 Monte Carlo 5D integral")

    child = np.random.SeedSequence(common.S).spawn(size)[rank]
    rng = np.random.default_rng(child)
    keys = comm.gather((rank, child.entropy, child.spawn_key, rng.random(2).round(6).tolist()),
                       root=0)
    rng = np.random.default_rng(child)            # restart stream after the peek above

    t0 = MPI.Wtime()
    local = local_moments(rng)
    t_local = MPI.Wtime() - t0
    total = np.empty(3)
    comm.Allreduce(local, total, op=MPI.SUM)       # the single reduction pass
    local_means = comm.gather(local[1] / local[0], root=0)
    times = comm.gather(t_local, root=0)

    if rank != 0:
        return
    n, s1, s2 = total
    mean = s1 / n
    var = (s2 - n * mean * mean) / (n - 1)        # pooled sample variance of f
    se = np.sqrt(var / n)
    lo, hi = mean - Z_99 * se, mean + Z_99 * se
    print("SeedSequence(S).spawn(size) - per-rank child streams:")
    for r, entropy, key, first in keys:
        print(f"  rank {r}: entropy={entropy} spawn_key={key} first draws={first} "
              f"local mean={local_means[r]:.6f}")
    print(f"samples: {int(n):,} total ({SAMPLES_PER_RANK:,} per rank x {size}), "
          f"slowest rank {max(times):.2f} s")
    print(f"single Allreduce([n, sum f, sum f^2]) -> n={int(n)}, sum={s1:.6f}, sumsq={s2:.6f}")
    print(f"I_hat           = {mean:.8f}")
    print(f"pooled variance = {var:.8f}  (std {np.sqrt(var):.6f})")
    print(f"standard error  = {se:.3e}")
    print(f"99% CI          = [{lo:.8f}, {hi:.8f}]  (half-width {Z_99 * se:.2e})")
    ref = gauss_legendre_reference()
    inside = lo <= ref <= hi
    print(f"sanity: Gauss-Legendre {GL_POINTS}^5 reference = {ref:.8f}, "
          f"|I_hat - ref| = {abs(mean - ref):.2e} = {abs(mean - ref) / se:.2f} SE, inside 99% CI: {inside}")
    spread = np.std(local_means, ddof=1)
    print(f"between-rank std of local means = {spread:.3e} vs expected sqrt(var/n_rank) = "
          f"{np.sqrt(var / SAMPLES_PER_RANK):.3e} (independent streams -> ratio ~1: "
          f"{spread / np.sqrt(var / SAMPLES_PER_RANK):.2f})")


if __name__ == "__main__":
    main()
