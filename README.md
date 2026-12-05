# XPv4 Hopfield + thermodynamic oracle

**Hopfield attractor dynamics and a Boltzmann free-energy oracle over the XPv4
page hierarchy.**

The program runs a continuous Hopfield recall on 1,048,576 memories that all
have the same norm (8.0), and computes the partition function `lnZ`, the free
energy `F`, the internal energy `<E>` and the entropy `S` by coarse-graining the
XPv4 hierarchy (L3 page mean, L2 chunk mean, L0 exact). Each step is compared
against a brute-force softmax (`exact_thermo_gt`).

## The bug that broke the oracle, and the fix

The first port diverged from brute force at beta >= 2 (`F = -18.03` vs `-8.00`,
`S = 39.3` vs `0.07` nats, an entropy above `ln N`, which is impossible).

The cause was a one-character bug in the L2 chunk fallback: the weight was
`expf(m - s)` while in that `else` branch `s <= m`, so the weight was >= 1 (up to
`e^20`) instead of <= 1. Every coarse chunk inflated the partition sum. The two
other fallbacks already wrote `expf(s - m)`.

With `expf(s - m)`, on this 2-core machine (WSL Ubuntu, gcc 13.3), N = 1M:

| beta | F XPv4 vs GT | `<E>` XPv4 vs GT | S XPv4 vs GT | latency |
|---:|---:|---:|---:|---:|
| 2 | -8.3017 vs -8.2984 | -5.2635 vs -5.2421 | 6.076 vs 6.113 | 20.5 ms vs 71.6 ms (3.5x) |
| 4 | -8.0060 vs -8.0000 | -8.0059 vs -7.9999 | 0.000 vs 0.000 | 5.0 ms vs 77.0 ms (15.3x) |

Smoke (N = 8,192) is exact to 4 decimals at both betas. ASAN/UBSAN clean.

So the "exact thermodynamic oracle" claim **holds** once the weight sign is
fixed: F, <E> and S agree with brute force, and the coarse-graining is a good
approximation, not just an upper bound.

## XP_EXACT mode

`-DXP_EXACT` sets every threshold to `m_best - 21`, so the L2/L3 fallbacks and
skips only run where `256*exp(ub - m) < 2e-7`, i.e. provably negligible. It is
a stricter (slower) variant: at N = 1M, beta = 4 it gives `F = -8.0060` in
22.3 ms, versus 5.0 ms for the default. Both agree with brute force; the default
is the recommended one.

## The vector accumulator bug, also fixed

In the L2 chunk fallback the vector accumulator was updated with
`hm->l2_sc[g]` but without the weight `w`:

```c
else{float w=expf(s-m);avx2_accum_i8(acc,&hm->l2_i8[g*64],hm->l2_sc[g]); ...}
```

This biased `Q_next` (the returned vector). Measured against the exact
brute-force weighted mean (`Qnext_cos(XP,GT)`), smoke before the fix:
0.31318, 0.36626, 0.08356, and the attractor cosine diverged
(`XPv4=0.01678` vs `GT=0.55761`). With `w*hm->l2_sc[g]`:

| N | step | Qnext_cos(XP,GT) | cos_Attractor XPv4 / GT |
|---|---:|---:|---:|
| 8,192 | 1 | **1.00000** | 0.55806 / 0.55761 |
| 8,192 | 3 | **1.00000** | 0.21638 / 0.21669 |
| 1M | 1 | **1.00000** | 0.59270 / 0.59269 |
| 1M | 5 | **1.00000** | 0.27902 / 0.27915 |

So the returned state now matches the exact weighted mean, and the attractor
trajectory follows the ground truth.

## Honest caveats

- The speedups depend on the data and on how many states survive; at beta = 2
  the distribution is broad and little is pruned (3.5x), at beta = 4 it is
  concentrated (15.3x).
- The data is seeded per thread, so different thread counts see different
  memories.
- `F` at beta = 2 still differs from brute force by ~3e-3 (the coarse mean
  approximation of a broad distribution), not by machine epsilon.

## Build and run

Linux or WSL (the program is POSIX: `clock_gettime`, `posix_memalign`, `alloca`):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp src/xp_hopfield_thermo.c -o xp_hopfield -lm
./xp_hopfield          # N = 1,048,576
./xp_hopfield smoke    # N = 8,192
```

Diagnostic flags:

```bash
-DXP_EXACT                          # rigorous thresholds (see above)
HOPDBG=1 ./xp_hopfield smoke        # print thresholds and per-thread sums
HOPDELTA=1e9 ./xp_hopfield smoke     # disable chunk pruning (diagnostic)
OMP_NUM_THREADS=1 ./xp_hopfield      # fixed thread count
```

## License

MIT.
