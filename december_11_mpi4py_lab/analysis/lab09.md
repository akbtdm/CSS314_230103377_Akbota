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
