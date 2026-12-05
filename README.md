# XPv4 Hopfield + thermodynamic oracle

**Hopfield attractor dynamics and a Boltzmann free-energy oracle over the XPv4
page hierarchy, with an honest verification log.**

The program runs a continuous Hopfield recall on 1,048,576 memories that all
have the same norm (8.0), and computes the partition function `lnZ`, the free
energy `F`, the internal energy `<E>` and the entropy `S` by coarse-graining the
XPv4 hierarchy (L3 page mean, L2 chunk mean, L0 exact). Each step is compared
against a brute-force softmax (`exact_thermo_gt`).

This repository is the program as provided, plus diagnostic flags, and the
results of running it on a 2-core Windows machine under WSL Ubuntu (4 hardware
threads, gcc 13.3, ASAN/UBSAN clean).

## What was verified here

- It builds and runs under `-fsanitize=address,undefined` with no report.
- Forcing every page through the exact L0 path (`HOPDELTA=1e9`) reproduces the
  brute-force oracle: at beta=2, `F = -8.0027 vs -8.0025`, `<E> = -7.9678 vs
  -7.9676`, `S = 0.070 vs 0.070` nats. The shared exact machinery is faithful.
- At low beta (0.5, 1.0) the default path matches GT to about `1e-3`.

## What does NOT hold here

At beta >= 2 the default path diverges from the ground truth (N = 8192, 4 threads):

| beta | F (XPv4 vs GT) | `<E>` (XPv4 vs GT) | S nats (XPv4 vs GT) |
|---:|---:|---:|---:|
| 0.5 | -18.29 vs -18.29 | -0.52 vs -0.52 | 8.885 vs 8.885 |
| 1.0 | -9.69 vs -9.69 | -2.20 vs -2.20 | 7.487 vs 7.487 |
| 2.0 | **-18.03 vs -8.00** | **+1.60 vs -7.97** | **39.3 vs 0.07** |
| 4.0 | **-18.05 vs -8.00** | **+2.37 vs -8.00** | **81.7 vs 0.00** |

The XPv4 entropy exceeds `ln N` (9.01 nats for N = 8192), which is impossible
for any probability distribution over N states: the partition sum is
overcounted. The Hopfield trajectory diverges too (after step 1, `cos = 0.02`
vs GT `0.50` on this machine's data).

So the "exact thermodynamic oracle" claim is **not established**: the method is
exact on the L0 path, but the L2/L3 coarse-graining is an approximation that
fails when the distribution concentrates.

## Why (root cause)

- **Coarse-graining.** The L2/L3 branches replace a group of states by the mean
  score plus `ln(multiplicity)`. At high beta the true distribution is
  concentrated on one state far above the mean, so this does not preserve the
  partition function.
- **The max is underestimated.** The pre-scan that seeds the threshold only
  looks at the 8 highest-upper-bound pages. The isolated target page can rank
  below them (measured: target page `ub ~ 16` vs the top-8 all `>= 16.78`), so
  `m_best = 5.2` instead of `16` at beta=2. Refining the max over every page
  (`HOPFIX`) gives the correct `16.0`, but the oracle stays wrong, which shows
  the coarse branches are the dominant error, not the seed.
- **Data depends on the thread count.** The memory RNG is seeded by the thread
  id, so the author's 8-thread run and this 4-thread machine do not see the same
  memories. That is why the author's pasted run matched GT and this one does not.

## A separate bug noticed

In the L2 branch the vector accumulator is updated with `hm->l2_sc[g]` but
without the weight `w = exp(s - m)`, so non-maximal chunks contribute their full
mean to `Q_next` (same pattern in the L3 branch). This biases the Hopfield
update independently of the partition sum.

## Honest caveats

- The source here is transcribed from the pasted program. A transcription error
  cannot be fully excluded, but the exact L0 path matching GT shows the shared
  machinery is faithful.
- The timings (0.6x to 176x) fluctuate with page-cache and thread scheduling;
  they are not the point and should not be read as a speedup claim.

## Build and run

Linux or WSL (the program is POSIX: `clock_gettime`, `posix_memalign`, `alloca`):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp src/xp_hopfield_thermo.c -o xp_hopfield -lm
./xp_hopfield          # N = 1,048,576
./xp_hopfield smoke    # N = 8,192
```

Diagnostic flags:

```bash
HOPDBG=1 ./xp_hopfield smoke        # print thresholds, per-thread sums
HOPFIX=1 ... (compile)               # refine the max over every page
HOPDELTA=1e9 ./xp_hopfield smoke     # force the exact L0 path everywhere
OMP_NUM_THREADS=1 ./xp_hopfield      # reproduce with a fixed thread count
```

## License

MIT.
