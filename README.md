# BOCPD Ultra

**Bayesian Online Change Point Detection — AVX2 Optimized**

A production-grade C implementation of Adams & MacKay (2007) BOCPD, engineered for low latency in high-frequency trading systems.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C Standard](https://img.shields.io/badge/C-C11-green.svg)](https://en.wikipedia.org/wiki/C11_(C_standard_revision))
[![SIMD](https://img.shields.io/badge/SIMD-AVX2-orange.svg)](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)

---

## Overview

BOCPD maintains a probability distribution over "run lengths" — time since the last changepoint — updated online with each observation. Unlike batch methods, it processes data sequentially with O(active_len) complexity per step.

**Use cases:** Volatility regime detection, trend break identification, adaptive filtering, real-time anomaly detection.

| Method | Latency | Detects | Online |
|--------|---------|---------|--------|
| CUSUM | ~100ns | Mean shift | ✓ |
| **BOCPD** | **~1-5µs** | **Mean + Variance** | **✓** |
| HMM | ~50µs | Regimes | ✓ |
| Offline CPD | ~10ms | All | ✗ |

**Benchmark Results (Intel Core i9):**

| Configuration | Throughput | Latency |
|---------------|------------|---------|
| Single detector | 864K obs/sec | 1.16 µs |
| Stationary data (100K) | 194K obs/sec | 5.2 µs |
| With changepoints (100K) | 208K obs/sec | 4.8 µs |
| Pool (100 instruments) | 2.13M obs/sec | 0.47 µs |
| Large scale (380 instruments) | 771K obs/sec | 1.30 µs |

---

## Performance

> **V4.0:** the single-pass core ran about 3-5× faster per step than V3.3 in a same-machine
> comparison, roughly 1.5 ns per active run length. The tables below and the Benchmark
> Results above are still V3.3 figures until they are re-measured on a quiet machine.

Measured on an Intel Core i9-14900KF pinned to one P-core, GCC 15, `-O3 -march=native`.

Cost is about 5.5 ns per active run length, so throughput depends on how long runs
get. Stationary data keeps nearly every run length alive and fills `max_run_length`,
while short streams stay fast because few run lengths exist yet.

### V3.3 Native Interleaved Layout + AVX2 Intrinsics

| Test Scenario | Throughput | Latency | Speedup vs Naive |
|---------------|------------|---------|------------------|
| Single detector | 864K obs/sec | 1.16 µs | 6.4× |
| Stationary data (100K obs) | 194K obs/sec | 5.2 µs | — |
| With changepoints (100K obs) | 208K obs/sec | 4.8 µs | — |
| Multi-detector pool (100) | 2.13M obs/sec | 0.47 µs | 4.8× |
| Large scale (380 × 500) | 771K obs/sec | 1.30 µs | — |

### Scaling by max_run_length

| max_run | Throughput | avg_active |
|---------|------------|------------|
| 64 | 1.73M obs/sec | 64.0 |
| 128 | 1.03M obs/sec | 128.0 |
| 256 | 617K obs/sec | 251.5 |
| 512 | 351K obs/sec | 490.9 |
| 1024 | 186K obs/sec | 980.0 |
| 2048 | 102K obs/sec | 1835.3 |
| 4096 | 65K obs/sec | 2846.6 |

### vs Reference Implementations

| Implementation | Throughput | Relative |
|----------------|------------|----------|
| Python (numpy) | ~1.2K obs/sec | 1× |
| Rust (changepoint) | ~22K obs/sec | 18× |
| Naive C | 136K obs/sec | 113× |
| **BOCPD Ultra V3.3** | **864K obs/sec** | **720×** |

---

## Architecture

> The Architecture and Optimizations sections below describe V3.3. V4.0 replaced the
> interleaved layout, ping-pong buffers, shifted stores and per-step lgamma with a single
> pass; the design is documented at the top of `asm/bocpd_ultra_opt_asm.c`.

```
┌─────────────────────────────────────────────────────────────────┐
│                    BOCPD Ultra V3.3                             │
├─────────────────────────────────────────────────────────────────┤
│  Custom lgamma (Lanczos + Stirling)                             │
│  ├─ Replaces slow libm lgamma() (~100 cycles → ~15 cycles)     │
│  ├─ Lanczos g=4.7421875 for small args                         │
│  └─ Stirling with Bernoulli coefficients for large args        │
├─────────────────────────────────────────────────────────────────┤
│  Native Interleaved Layout                                      │
│  ├─ 256-byte superblocks (4 run lengths × 8 parameters)        │
│  ├─ Prediction params first (cache-friendly)                   │
│  └─ Zero-copy: no per-step data transformation                 │
├─────────────────────────────────────────────────────────────────┤
│  Ping-Pong Double Buffering                                     │
│  ├─ Two interleaved buffers, alternating each step             │
│  ├─ Zero memmove operations                                    │
│  └─ Implicit +1 shift via buffer swap                          │
├─────────────────────────────────────────────────────────────────┤
│  AVX2 Intrinsics                                                │
│  ├─ 4 elements/iteration                                        │
│  ├─ Estrin polynomial evaluation (reduced latency)              │
│  └─ IEEE-754 exponent bit manipulation                          │
├─────────────────────────────────────────────────────────────────┤
│  Pool Allocator                                                 │
│  ├─ Single malloc for N detectors                              │
│  ├─ Cache-friendly sequential layout                           │
│  └─ Reduced TLB pressure                                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Algorithm

### Bayesian Online Change Point Detection

At each timestep t with observation x_t, BOCPD updates the run-length distribution:

1. **Predict**: Compute P(x_t | run_length = r) via Student-t posterior predictive
2. **Growth**: P(r_t = r) ∝ P(r_{t-1} = r-1) · P(x_t | run) · (1 - H)
3. **Changepoint**: P(r_t = 0) ∝ Σᵣ P(r_{t-1} = r) · P(x_t | run) · H
4. **Normalize**: Ensure Σᵣ P(r_t = r) = 1

Where H = 1/λ is the hazard rate.

### Normal-Gamma Conjugate Model

For Gaussian data with unknown mean μ and variance σ²:

**Prior:** p(μ, τ) = Normal(μ | μ₀, (κ₀τ)⁻¹) · Gamma(τ | α₀, β₀)

**Posterior Predictive (Student-t):**
```
p(x | data) = Student-t(x | μₙ, σ²ₙ, νₙ)

where:
  νₙ = 2αₙ                    (degrees of freedom)
  σ²ₙ = βₙ(κₙ+1)/(αₙκₙ)       (scale)
```

### Detection Signal

The key signal is **not** r[0] directly, but:

1. **MAP drop**: argmax(r) suddenly falls from high to low
2. **Short-run probability**: P(r < k) spikes at changepoints
```
Time:    1   2   3   4   5   6   7   8   9  10  11  12
Data:    ~~~~~~~~~~~~ normal ~~~~~~~~~~~~  | !! SHIFT !!
MAP rl:  1   2   3   4   5   6   7   8   9   2   3   4
P(r<5):  .9  .5  .3  .2  .1  .1  .1  .1  .1  .8  .6  .4
                                            ↑
                                         DETECTED
```

---

## Optimizations

This section details the engineering behind the detector's throughput.

### Custom lgamma Implementation (2× Speedup)

**Problem:** The Student-t log-pdf requires `lgamma((ν+1)/2) - lgamma(ν/2)` for every run length. The standard library `lgamma()` is extremely slow (~100+ cycles) and dominates runtime.

**Solution:** Implement custom lgamma using Lanczos approximation for small arguments and Stirling series for large arguments:

```c
// Lanczos approximation (ν < 40): ~15 cycles
// g = 4.7421875 (exactly representable in binary)
double lgamma_lanczos(double x) {
    static const double c[7] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012
    };
    // Horner's method evaluation...
}

// Stirling series (ν ≥ 40): ~12 cycles
// ln Γ(x) ≈ (x-½)ln(x) - x + ½ln(2π) + Σ B_{2k}/(2k(2k-1)x^{2k-1})
double lgamma_stirling(double x) {
    // Bernoulli number coefficients B₂, B₄, B₆, B₈, B₁₀, B₁₂
    // Achieves ~15 digits precision for x ≥ 40
}
```

**Impact:** Replacing `libm lgamma()` with custom implementation gave **~100% speedup** (2× faster). This was the single largest optimization.

### Precomputed Student-t Constants

Full Student-t log-pdf:
```
ln p(x) = lgamma((ν+1)/2) - lgamma(ν/2) - ½ln(νπσ²) - ((ν+1)/2)·ln(1 + z²/(νσ²))
```

Optimized (constants precomputed when posterior updates):
```
ln p(x) = C₁ - C₂ · log1p(z² · inv_σ²ν)

C₁ = lgamma(α+½) - lgamma(α) - ½ln(2απσ²)   ← precomputed at update time
C₂ = α + ½                                    ← precomputed
inv_σ²ν = 1/(σ²·2α)                          ← precomputed
```

**Hot path:** 1 multiply, 1 FMA, 1 log1p. **No lgamma, no division.**

The lgamma calls happen only during posterior updates (once per run length that survives truncation), not during prediction (which runs for all active run lengths).

### V3 Native Interleaved Memory Layout

**Problem:** V2 required O(n) `build_interleaved()` transformation every observation to convert separate arrays into SIMD-friendly format.

**Solution:** Store parameters directly in 256-byte superblocks:
```
V2 Layout (separate arrays + staging buffer):
  mu[]:      [μ₀ μ₁ μ₂ μ₃ ...]     ← separate allocation
  C1[]:      [c₀ c₁ c₂ c₃ ...]     ← separate allocation
  C2[]:      [d₀ d₁ d₂ d₃ ...]     ← separate allocation
  inv_ssn[]: [e₀ e₁ e₂ e₃ ...]     ← separate allocation
  
  build_interleaved(): O(n) copy every step!

V3 Layout (native 256-byte superblocks):
  Block 0 (bytes 0-255):
    [μ₀ μ₁ μ₂ μ₃]     offset 0    (prediction)
    [c₀ c₁ c₂ c₃]     offset 32   (prediction)
    [d₀ d₁ d₂ d₃]     offset 64   (prediction)
    [e₀ e₁ e₂ e₃]     offset 96   (prediction)
    [κ₀ κ₁ κ₂ κ₃]     offset 128  (update)
    [α₀ α₁ α₂ α₃]     offset 160  (update)
    [β₀ β₁ β₂ β₃]     offset 192  (update)
    [n₀ n₁ n₂ n₃]     offset 224  (update)
  Block 1 (bytes 256-511):
    ... next 4 elements ...
```

**Impact:** Eliminated O(n) copy, direct SIMD access. ~20% overall speedup.

### Ping-Pong Double Buffering

**Problem:** BOCPD reads from run length r but writes to r+1. Naive approach requires `memmove()` after every step to shift the distribution.

**Solution:** Maintain two buffers, alternate between them:
```
Step t (cur_buf = 0):
  Read:  interleaved[0][r]     → posterior for run length r
  Write: interleaved[1][r+1]   → updated posterior at r+1
  Flip:  cur_buf = 1

Step t+1 (cur_buf = 1):
  Read:  interleaved[1][r]     → now contains what was r+1
  Write: interleaved[0][r+1]   → write to other buffer
  Flip:  cur_buf = 0
```

**Benefits:**
- Zero `memmove()` operations (was O(n) per step)
- Implicit +1 index shift via buffer swap
- No data hazards between read and write

**Impact:** Eliminates ~15-20% overhead from memory copies.

### Shifted Store with AVX2 Permute

**Problem:** Ping-pong update reads from index i, writes to index i+1. With interleaved blocks, this crosses block boundaries.

**Solution:** Use `vpermpd` to rotate vector, `vblendpd` to merge with existing blocks:
```asm
; Input: [v0, v1, v2, v3] for indices [i, i+1, i+2, i+3]
; Output: write to indices [i+1, i+2, i+3, i+4] spanning two blocks

vpermpd     ymm_rot, ymm_vals, 0x93    ; [v3, v0, v1, v2]
vblendpd    ymm_k,  ymm_exist_k,  ymm_rot, 0b1110  ; block k: lanes 1,2,3
vblendpd    ymm_k1, ymm_exist_k1, ymm_rot, 0b0001  ; block k+1: lane 0
```

**Performance:** 6 cycles vs ~16 cycles for scalar stores.

### Polynomial Approximations

#### log(1+t) via the Full-Range Log

The Student-t log-pdf requires log(1 + t) where t = z²/σ²ν.

t has no upper bound, because an outlier can make it arbitrarily large, so a Taylor
series in t cannot be used. It diverges past t = 1, and a truncated one goes negative
and makes outliers look near-certain. Instead, 1 + t is split into exponent and mantissa:
```
1 + t = 2^e · m, with m in [1, 2)

log(1+t) = e·ln2 + 2·s·(1 + s²/3 + s⁴/5 + s⁶/7 + s⁸/9),  s = (m-1)/(m+1)
```

s stays below 1/3 for every t, so the series is accurate across the whole range.
Rounding in 1 + t loses very small t, which is harmless because ln(p) only needs
absolute accuracy.

#### exp via Estrin's Scheme

**Problem:** Horner's method for exp() has 6-deep dependency chain.

**Solution:** Estrin's scheme groups terms to reduce depth:
```
exp(x) = 2^k · 2^f   where k = round(x/ln2), f = frac(x/ln2), |f| ≤ 0.5

2^f ≈ 1 + f·c₁ + f²·c₂ + f³·c₃ + f⁴·c₄ + f⁵·c₅ + f⁶·c₆

Estrin (depth 4):
  p01 = 1 + f·c₁           }
  p23 = c₂ + f·c₃          } parallel (level 1)
  p45 = c₄ + f·c₅          }
  
  f² = f · f
  
  q0123 = p01 + f²·p23     } parallel (level 2)
  q456  = p45 + f²·c₆      }
  
  f⁴ = f² · f²
  
  result = q0123 + f⁴·q456   (level 3)
```

**Impact:** ~5% improvement on polynomial evaluation.

#### IEEE-754 Exponent Reconstruction

Computing 2^k without libm:
```asm
vcvtpd2dq   xmm0, ymm_k          ; k → int32
vpmovsxdq   ymm0, xmm0           ; sign-extend to int64
vpaddq      ymm0, ymm0, [bias]   ; add exponent bias (1023)
vpsllq      ymm0, ymm0, 52       ; shift to exponent field
; ymm0 now contains bit pattern for 2^k as double
```

Direct bit manipulation: 4 integer ops vs expensive floating-point pow().

---

## Configuration

### Prior Parameters

| Parameter | Typical Range | Effect |
|-----------|---------------|--------|
| `mu0` | 0 | Prior mean center |
| `kappa0` | 0.001 - 0.1 | Lower = faster adaptation |
| `alpha0` | 0.5 - 5 | Variance prior shape |
| `beta0` | Scale to data | E[σ²] ≈ β₀/(α₀-1) |

**Daily returns (σ ≈ 1-2%):**
```c
bocpd_prior_t prior = {
    .mu0 = 0.0,
    .kappa0 = 0.01,
    .alpha0 = 2.0,
    .beta0 = 0.0002    // E[σ²] ≈ 0.0001
};
```

### Hazard Rate (λ)

| Data Frequency | λ | Expected regime duration |
|----------------|---|--------------------------|
| Tick data | 1000-10000 | Many ticks per regime |
| 1-minute bars | 200-500 | ~1-2 changes per day |
| Daily bars | 50-200 | ~1 change per month |

---

## Quick Start

### Single Detector
```c
#include "bocpd_asm.h"

bocpd_asm_t detector;
bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

bocpd_ultra_init(&detector, 200.0, prior, 1024);

for (int i = 0; i < n_observations; i++) {
    bocpd_ultra_step(&detector, data[i]);
    
    if (detector.p_changepoint > 0.5) {
        printf("Changepoint detected at t=%zu\n", detector.t);
    }
}

bocpd_ultra_free(&detector);
```

### Pool of Detectors
```c
bocpd_pool_t pool;
bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

bocpd_pool_init(&pool, 100, 200.0, prior, 1024);

for (int t = 0; t < n_steps; t++) {
    for (int i = 0; i < 100; i++) {
        bocpd_asm_t *det = bocpd_pool_get(&pool, i);
        bocpd_ultra_step(det, data[i][t]);
    }
}

bocpd_pool_free(&pool);
```

---

## Memory Usage

| Capacity | Memory | Notes |
|----------|--------|-------|
| 64 | ~7 KB | Minimum practical |
| 256 | ~25 KB | Low-latency trading |
| 512 | ~50 KB | General use |
| 1024 | ~99 KB | Long regimes |
| 2048 | ~197 KB | Extended analysis |

A third of this is tables, and a pool shares one copy between all its detectors.

---

## Design Philosophy: Why Not Faster?

Faster is possible — but not without sacrificing correctness.

### What We Refused To Do

| Rejected Optimization | Potential Gain | Why We Refused |
|----------------------|----------------|----------------|
| Low-order polynomials | +7-15% | Tail probabilities span 300+ orders of magnitude |
| Approximate pruning (top-K) | +30-70% | Makes posterior non-Bayesian |
| float16/float32 | +10-20% | Underflows at ~1e-38; run-lengths hit 1e-200 |
| Top-1 path tracking | +3000% | Not Bayesian, can't quantify uncertainty |
| Bit-hack exponentiation | +15-25% | Numerically unsafe for BOCPD ranges |

### The Bottom Line

Anyone claiming 10M+ obs/sec for "BOCPD" is likely doing top-1 path tracking or using garbage polynomials. That's not Bayesian inference.

For trading systems where wrong signals cost real money, correct inference is worth the cost of tracking every run length.

---

## References

1. **Adams, R. P., & MacKay, D. J. C.** (2007). Bayesian Online Changepoint Detection. *arXiv:0710.3742*. [[PDF]](https://arxiv.org/pdf/0710.3742.pdf)

2. **Murphy, K. P.** (2007). Conjugate Bayesian analysis of the Gaussian distribution. [[PDF]](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf)

3. **Intel Intrinsics Guide**. [[Link]](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)

4. **Agner Fog's Optimization Manuals**. [[Link]](https://www.agner.org/optimize/)

---

## Version History

| Version | Throughput | Key Changes |
|---------|------------|-------------|
| V1 (Naive) | 52K obs/sec | Reference implementation |
| V2 | 525K obs/sec | Ping-pong buffers, AVX2 kernel |
| V3 | 1.5M obs/sec | Native interleaved layout |
| V3.2 | 5.14M obs/sec | Optimized ASM kernel, pool allocator |
| V3.3 | 194K-864K obs/sec | Removed ASM (no faster than intrinsics), fixed diverging log1p |
| **V4.0** | **about 3-5× V3.3** | Single-pass core, unit-independent truncation |

Figures before V3.3 are not comparable. A diverging log1p kept collapsing the detector
to about 60 run lengths, so it did far less work than a correct detector does.

### Upgrading to V4.0

- `detector.r` is gone. Read the distribution with `bocpd_ultra_get_posterior()`.
- The interleaved-layout macros (`BOCPD_IBLK_*`, `BOCPD_CUR_BUF`) are gone.
- The first observation goes through the normal update, so run length k now means exactly
  k observations: `map_runlength` reads one higher than before on a run from the start.
- `active_len` is 1 before the first observation, not 0.
- `bocpd_ultra_init()` and `bocpd_pool_init()` reject a non-positive `kappa0`, `alpha0` or `beta0`.
- The library now needs libm. CMake links it for you.

---

## License

MIT License. See [LICENSE](LICENSE).

---

*Built for speed. Designed for trading. Open for all.*
