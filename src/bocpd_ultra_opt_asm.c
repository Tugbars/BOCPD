/**
 * @file bocpd_ultra_opt_asm.c
 * @brief Ultra-Optimized Bayesian Online Changepoint Detection (BOCPD)
 * @version 4.0 - Single-Pass Core
 *
 * =============================================================================
 * THEORETICAL BACKGROUND
 * =============================================================================
 *
 * WHAT IS CHANGEPOINT DETECTION?
 * ------------------------------
 * Time series data often exhibit sudden changes in their statistical properties.
 * For example, a sensor might suddenly start reading higher values due to a
 * fault, or stock prices might shift regime after news. Changepoint detection
 * identifies WHEN these changes occur.
 *
 * THE BOCPD ALGORITHM (Adams & MacKay, 2007)
 * ------------------------------------------
 * BOCPD is an ONLINE algorithm - it processes one observation at a time and
 * immediately outputs the probability that a changepoint just occurred.
 *
 * Key insight: Instead of asking "did a changepoint happen?", BOCPD maintains
 * a probability distribution over "run lengths" - how many observations since
 * the last changepoint.
 *
 *   r_t = run length at time t
 *   P(r_t | x_{1:t}) = probability distribution over run lengths
 *
 * At each timestep, BOCPD considers two possibilities:
 *   1. The run continues: r_t = r_{t-1} + 1
 *   2. A changepoint occurred: r_t = 0
 *
 * THE GENERATIVE MODEL
 * --------------------
 * BOCPD assumes data is generated as follows:
 *   1. At each timestep, with probability H (hazard), a changepoint occurs
 *   2. Between changepoints, data comes from a stationary distribution
 *   3. After a changepoint, the distribution parameters reset
 *
 * This implementation uses a NORMAL likelihood with UNKNOWN mean and variance,
 * which leads to a Student-t predictive distribution (see below).
 *
 * THE RECURSION
 * -------------
 * Let r be run length, x be observation, π be predictive probability.
 *
 * Growth probability (run continues):
 *   P(r_t = r+1, x_{1:t}) = P(r_{t-1} = r, x_{1:t-1}) × π(x_t | r) × (1 - H)
 *
 * Changepoint probability (run resets):
 *   P(r_t = 0, x_{1:t}) = Σ_r P(r_{t-1} = r, x_{1:t-1}) × π(x_t | r) × H
 *
 * where π(x_t | r) is the predictive probability of x_t given run length r.
 *
 * THE NORMAL-INVERSE-GAMMA CONJUGATE PRIOR
 * ----------------------------------------
 * For a Normal likelihood with unknown μ and σ², the conjugate prior is
 * Normal-Inverse-Gamma (NIG):
 *
 *   μ | σ² ~ Normal(μ₀, σ²/κ₀)
 *   σ²     ~ Inverse-Gamma(α₀, β₀)
 *
 * After c observations in a run, with z = x - μ for the next observation x:
 *   κ_c = κ₀ + c
 *   α_c = α₀ + c/2
 *   μ_new = μ + z / (κ + 1)
 *   β_new = β + κ z² / (2(κ + 1))
 *
 * THE STUDENT-T PREDICTIVE DISTRIBUTION
 * -------------------------------------
 * Given NIG posterior with parameters (μ, κ, α, β), the predictive
 * distribution for the next observation is Student-t with ν = 2α degrees of
 * freedom and scale σ² = β(κ+1)/(ακ):
 *
 *   ln p(x) = ln Γ(α+½) - ln Γ(α) - ½·ln(νπσ²) - (α+½)·ln(1 + z²/(νσ²))
 *
 * =============================================================================
 * THE SINGLE-PASS IDENTITY
 * =============================================================================
 *
 * The predictive and the posterior update look like separate calculations, but
 * they share one quantity. Substituting σ² and ν:
 *
 *   1 + z²/(νσ²) = 1 + κz²/(2β(κ+1)) = β_new / β          (exactly)
 *   νπσ²         = 2πβ(κ+1)/κ
 *
 * so the log predictive collapses to
 *
 *   ln p(x) = K(c) + α·(ln β - ln β_new) - ½·ln β_new
 *   K(c)    = ln Γ(α+½) - ln Γ(α) - ½·ln(2π(κ+1)/κ)
 *
 * Three things follow:
 *
 *  - κ and α depend only on the count c, never on the data. So K, α, κ/(2(κ+1))
 *    and 1/(κ+1) are tables built once per prior. No lgamma runs per step, and
 *    κ and α are not stored per run length at all.
 *
 *  - β_new is what the update needs anyway, so prediction and update are one
 *    loop instead of two.
 *
 *  - ln β_new, computed now, is next step's ln β. Each run length costs one log
 *    and one exp.
 *
 * HYPOTHESES STAY IN PLACE
 * ------------------------
 * A run of length r becomes a run of length r+1 by moving the head one slot
 * down, not by moving the data: index i always lives at address head + i, and
 * the new run length 0 is written at head - 1. That removes the ping-pong
 * buffers and shifted stores earlier versions needed. The arrays hold a quarter
 * more than the capacity, so the head reaches 0 and the live data is copied back
 * up once every capacity / 4 steps.
 *
 * DEFERRED NORMALIZATION
 * ----------------------
 * Normalizing needs the total, which is only known after the loop, and a second
 * pass over the weights would give back part of what fusing saved. Instead the
 * weights stay unnormalized and the next step multiplies by the stored
 * 1 / total as it reads them. Nothing accumulates, because each step divides out
 * exactly the total the previous step produced.
 *
 * TRUNCATION
 * ----------
 * Without truncation the number of run lengths grows without bound. After each
 * step, trailing hypotheses below trunc_thresh of the total probability are
 * dropped. The test is against the normalized probability: the density scales
 * with the units of the data, so comparing raw densities would make the number
 * of hypotheses kept depend on those units.
 *
 * RUNS LONGER THAN THE CAPACITY
 * -----------------------------
 * The tables end at the capacity, and a run can outlast it. Dropping the run
 * there would discard the true hypothesis on stationary data. What is left is
 * runs that all started too late, the most likely of them keeps changing, and
 * the detector reports changes that never happened.
 *
 * So the last slot stands for every run of capacity - 1 observations or more,
 * and two such runs are kept in it. Each has its own count, mean and β, and is
 * scored from that count outside the vector loop, so its predictive is still
 * exact. The slot's probability is the sum of theirs.
 *
 * On each step the run that has just reached capacity - 1 observations arrives
 * at the slot as a third. The two most probable of the three stay. The third is
 * merged into the most probable: its probability is added there, and its
 * statistics are given up for good.
 *
 * One run would be enough to stop the false changes, but not to see a faint
 * real one. A new run would have to outweigh the old one by the time it reached
 * the slot, and a change too faint to show in capacity - 1 observations never
 * would. With two, the old run and the strongest newer one both stay, and go on
 * gathering evidence until one of them wins.
 *
 * The third goes to the most probable run, not to the one nearest it in age.
 * On stationary data that keeps the stray probability with the run that is
 * right. Measured, either other choice (the nearest run, or no run at all)
 * reported several times as many changes that were not there.
 *
 * Up to capacity - 1 observations nothing changes: every run has a hypothesis
 * of its own.
 *
 * =============================================================================
 * VERSION HISTORY
 * =============================================================================
 *
 * V4.0: Single-pass core built on the identity above. Prediction and update are
 *       one loop, per-run-length state fell from 144 to 32 bytes, and lgamma left
 *       the step. Truncation is unit independent. The run-length distribution is
 *       read through bocpd_ultra_get_posterior(), because `r` no longer exists.
 *
 * V3.3: Removed the assembly kernels, which ran no faster than these intrinsics.
 *       Replaced the Taylor log1p, which diverged past t = 1 and made outliers
 *       look likely, with a full-range log.
 *
 * V3.2: Optimized lgamma dispatch.
 *
 * V3.1: Fixed scalar/SIMD consistency bug.
 *
 * V3.0: Eliminated O(n) build_interleaved() by storing posteriors directly
 *       in SIMD-friendly interleaved format (256-byte superblocks).
 *
 * V2.x: Used separate arrays for each parameter, required O(n) gather/build
 *       step before each prediction loop.
 *
 * V1.x: Scalar implementation, no SIMD optimization.
 */

#define _USE_MATH_DEFINES
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#include "bocpd_asm.h"
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#ifdef _WIN32
#include <malloc.h>
#endif

#ifdef _MSC_VER
#define NEVER_INLINE __declspec(noinline)
#else
#define NEVER_INLINE __attribute__((noinline))
#endif

/* Pool detectors rely on this to stay on separate cache lines; see the padding
 * note in bocpd_asm_t. If this fires after adding a field, resize reserved_pad. */
typedef char bocpd_asm_size_is_cache_line_multiple[
    (sizeof(bocpd_asm_t) % 64 == 0) ? 1 : -1];

/*=============================================================================
 * MEMORY LAYOUT
 *
 * Tables: four arrays of `capacity` doubles, indexed by observation count.
 * State:  four arrays of state_doubles(capacity) doubles, indexed by head + i.
 *
 * CAPACITY
 * The capacity is the requested run length rounded up to a multiple of 8. The
 * tables are read four entries at a time with aligned loads, and in a pool each
 * detector's state has to start on a cache line of its own. A multiple of 8
 * gives both. Nothing here needs a power of two.
 *
 * HEAD ROOM
 * The head starts head_room(capacity) slots up and moves down one slot per
 * step. When it reaches 0 the live state is copied back up, so the room decides
 * how often that happens and how much larger than the capacity the arrays are.
 * A quarter of the capacity is enough: with room for the whole capacity, which
 * doubles the arrays, a step measured no faster. Below 32 slots the copies
 * begin to show, so that is the least.
 *
 * The extra 16 doubles keep the four state arrays from starting at the same
 * offset within a 4 KB page, which would make them compete for the same cache
 * sets and alias each other's stores.
 *=============================================================================*/

/* The largest request whose byte counts cannot overflow a size_t. No machine
 * holds this much: a request this size fails in the allocator, not here. */
#define MAX_RUN_LENGTH (SIZE_MAX / 256)

static size_t round_capacity(size_t max_run_length)
{
    size_t cap = (max_run_length + 7) & ~(size_t)7;
    return cap < 32 ? 32 : cap;
}

static size_t head_room(size_t cap)
{
    size_t room = cap / 4;
    return room < 32 ? 32 : room;
}

static size_t state_doubles(size_t cap)
{
    return cap + head_room(cap) + 16;
}

static size_t table_bytes(size_t cap)
{
    return 4 * cap * sizeof(double);
}

static size_t state_bytes(size_t cap)
{
    return 4 * state_doubles(cap) * sizeof(double);
}

static void *alloc_zeroed(size_t bytes)
{
#ifdef _WIN32
    void *p = _aligned_malloc(bytes, 64);
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0)
        p = NULL;
#endif
    if (p)
        memset(p, 0, bytes);
    return p;
}

static void free_aligned(void *p)
{
#ifdef _WIN32
    if (p) _aligned_free(p);
#else
    free(p);
#endif
}

static int config_is_valid(double hazard_lambda, bocpd_prior_t prior,
                           size_t max_run_length)
{
    return hazard_lambda > 0.0 &&
           max_run_length >= 16 && max_run_length <= MAX_RUN_LENGTH &&
           prior.kappa0 > 0.0 && prior.alpha0 > 0.0 && prior.beta0 > 0.0;
}

/**
 * @brief Fill the per-count tables for a prior.
 *
 * ln Γ(α+½) - ln Γ(α) comes from a recurrence rather than two lgamma calls per
 * entry. With g(c) for that difference at α_c = α₀ + c/2:
 *
 *   g(c+1) = ln Γ(α_c + 1) - ln Γ(α_c + ½) = ln(α_c) - g(c)
 *
 * This is also more accurate at large c, where lgamma's result is huge and the
 * difference of two of them loses digits. Rounding does not grow, because the
 * alternating sign keeps it from compounding.
 */
static void build_tables(double *tables, size_t cap, bocpd_prior_t prior)
{
    double *log_norm = tables;
    double *alpha = tables + cap;
    double *beta_gain = tables + 2 * cap;
    double *mu_gain = tables + 3 * cap;

    double gamma_ratio = lgamma(prior.alpha0 + 0.5) - lgamma(prior.alpha0);

    for (size_t c = 0; c < cap; c++)
    {
        double k = prior.kappa0 + (double)c;
        double a = prior.alpha0 + 0.5 * (double)c;

        log_norm[c] = gamma_ratio - 0.5 * log(2.0 * M_PI * (k + 1.0) / k);
        alpha[c] = a;
        beta_gain[c] = k / (2.0 * (k + 1.0));
        mu_gain[c] = 1.0 / (k + 1.0);

        gamma_ratio = log(a) - gamma_ratio;
    }
}

/* Defined with log_avx2(), further down */
static double log_avx2_one(double x);

/**
 * @brief ln(beta0) as a new run needs it.
 *
 * A run's first step subtracts the log of its new β from this, and α multiplies
 * the difference. The log of the new β comes from log_avx2(), so this one has
 * to as well: the two then err alike and the errors cancel. With the exact
 * log from libm here, nothing cancels, and the first density of every run is
 * off by up to 2e-11 × α: 2e-4 for a prior whose α is 12 million.
 */
static double ln_beta_of_new_run(double beta0)
{
    return log_avx2_one(beta0);
}

/** @brief Set up the configuration fields shared by init and pool init. */
static void configure(bocpd_asm_t *b, double hazard_lambda, bocpd_prior_t prior,
                      size_t cap, const double *tables, double *state)
{
    b->capacity = cap;
    b->hazard = 1.0 / hazard_lambda;
    b->one_minus_h = 1.0 - b->hazard;
    b->trunc_thresh = 1e-6;
    b->prior = prior;
    b->ln_beta0 = ln_beta_of_new_run(prior.beta0);

    b->tbl_log_norm = tables;
    b->tbl_alpha = tables + cap;
    b->tbl_beta_gain = tables + 2 * cap;
    b->tbl_mu_gain = tables + 3 * cap;

    b->mu = state;
    b->beta = state + state_doubles(cap);
    b->ln_beta = state + 2 * state_doubles(cap);
    b->weight = state + 3 * state_doubles(cap);
}

/**
 * @brief Return to the state before any observation: one hypothesis, the prior.
 *
 * Nothing needs clearing. Slots past the live range are never read with a
 * nonzero weight, because each step zeroes the weights of the padding lanes.
 */
static void start_fresh(bocpd_asm_t *b)
{
    size_t head = head_room(b->capacity);

    b->head = head;
    b->active_len = 1;
    b->inv_total = 1.0;
    b->weight[head] = 1.0;
    b->mu[head] = b->prior.mu0;
    b->beta[head] = b->prior.beta0;
    b->ln_beta[head] = b->ln_beta0;
    b->tail[0].count = 0;
    b->tail[1].count = 0;

    b->t = 0;
    b->map_runlength = 0;
    b->p_changepoint = 0.0;
    b->predictive = 1.0;
}

/**
 * @brief Whether x is neither NaN nor infinite.
 *
 * Both have every exponent bit set. The bits are tested, not the value, so that
 * the check survives a build that assumes finite math, which may delete a
 * floating-point comparison.
 */
static inline int is_finite(double x)
{
    uint64_t bits;

    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

/*=============================================================================
 * FAST MATHEMATICAL FUNCTIONS
 *
 * libm has no vector log or exp to call portably, and both sit in the hot loop.
 *=============================================================================*/

/**
 * @brief ln(x) for positive x, 4 lanes, absolute error about 2e-11.
 *
 * Accuracy matters more here than it first seems. ln p multiplies the difference
 * of two logs by α, which is alpha0 plus half the run's count, so log error is
 * magnified by that much in the density.
 *
 * What keeps that small is that both logs come from here, at nearly the same
 * argument, where the error is nearly the same and cancels. It does not cancel
 * on the one step where a run's β passes a power of two times √2: the error of
 * the series changes sign there, and that step is off by about 4e-11 × α. With
 * alpha0 in the thousands or less this is far below the error of the exp.
 *
 * x = 2^e × m with m in [1/√2, √2), then ln(m) = 2·atanh(s), s = (m-1)/(m+1).
 * Centring m on 1 keeps |s| below 0.172, so the series can stop at s¹¹.
 *
 * Subtracting the bit pattern of 1/√2 before splitting does the centring without
 * a compare and blend: exponent and mantissa are adjacent bit fields, so the
 * borrow moves any x below that threshold into the next exponent down. Adding
 * the exponent bias at the same time keeps the field positive, because AVX2 has
 * no 64-bit arithmetic shift.
 *
 * e reaches double form through 2^52: OR-ing a small integer into the mantissa
 * of 2^52 gives 2^52 + integer, and subtracting recovers it, which AVX2 otherwise
 * has no instruction for.
 *
 * +infinity comes back as about 710, not as infinity. β overflows when an
 * observation is too large to square, and this is what leaves that run with
 * almost no probability instead of putting infinities into the weights. NaN must
 * not get here, because its result depends on its sign bit: bocpd_ultra_step()
 * keeps non-finite observations out.
 */
static inline __m256d log_avx2(__m256d x)
{
    const long long sqrt_half_bits = 0x3FE6A09E667F3BCDLL;

    const __m256i to_biased = _mm256_set1_epi64x(0x3FF0000000000000LL - sqrt_half_bits);
    const __m256i mantissa_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    const __m256i m_base = _mm256_set1_epi64x(sqrt_half_bits);
    const __m256i two52_bits = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d two52_plus_bias = _mm256_set1_pd(4503599627371519.0);  /* 2^52 + 1023 */
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d ln2 = _mm256_set1_pd(0.6931471805599453);

    __m256i shifted = _mm256_add_epi64(_mm256_castpd_si256(x), to_biased);
    __m256d m = _mm256_castsi256_pd(
        _mm256_add_epi64(_mm256_and_si256(shifted, mantissa_mask), m_base));
    __m256d e = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(shifted, 52), two52_bits)),
        two52_plus_bias);

    __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    __m256d s2 = _mm256_mul_pd(s, s);

    /* 2·atanh(s) / s = 2 + 2s²/3 + 2s⁴/5 + 2s⁶/7 + 2s⁸/9 + 2s¹⁰/11 */
    __m256d p = _mm256_set1_pd(2.0 / 11.0);
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(2.0 / 9.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(2.0 / 7.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(2.0 / 5.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(2.0 / 3.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(2.0));

    return _mm256_fmadd_pd(e, ln2, _mm256_mul_pd(s, p));
}

/** @brief ln(x) for one value, with exactly the errors of log_avx2(). */
static double log_avx2_one(double x)
{
    return _mm_cvtsd_f64(_mm256_castpd256_pd128(log_avx2(_mm256_set1_pd(x))));
}

/**
 * @brief exp(v), 4 lanes, relative error about 1e-7, clamped to [1e-300, e^700].
 *
 * exp(v) = 2^k × 2^f with k = round(v/ln2) and |f| ≤ ½.
 *
 * Adding 1.5 × 2^52 rounds v/ln2 to an integer, because at that magnitude a
 * double has no fractional bits, and leaves the integer in the low mantissa bits.
 * Folding the exponent bias 1023 into the same constant means a single shift
 * then builds 2^k.
 *
 * The lower clamp keeps probabilities positive and the smallest products out of
 * the denormal range, where multiplies get slow. Clamping with max first sends
 * a NaN to the lower bound.
 *
 * The polynomial uses Estrin's scheme: three levels of independent FMAs rather
 * than six dependent ones.
 */
static inline __m256d exp_avx2(__m256d v)
{
    const __m256d lowest = _mm256_set1_pd(-690.7755278982137);  /* ln(1e-300) */
    const __m256d highest = _mm256_set1_pd(700.0);
    const __m256d inv_ln2 = _mm256_set1_pd(1.4426950408889634);
    const __m256d round_magic = _mm256_set1_pd(6755399441056767.0);  /* 1.5·2^52 + 1023 */
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d c1 = _mm256_set1_pd(0.6931471805599453);     /* ln(2) */
    const __m256d c2 = _mm256_set1_pd(0.24022650695910072);    /* ln(2)²/2! */
    const __m256d c3 = _mm256_set1_pd(0.05550410866482158);    /* ln(2)³/3! */
    const __m256d c4 = _mm256_set1_pd(0.009618129107628477);   /* ln(2)⁴/4! */
    const __m256d c5 = _mm256_set1_pd(0.0013333558146428443);  /* ln(2)⁵/5! */
    const __m256d c6 = _mm256_set1_pd(0.00015403530393381608); /* ln(2)⁶/6! */

    __m256d clamped = _mm256_min_pd(_mm256_max_pd(v, lowest), highest);
    __m256d t = _mm256_mul_pd(clamped, inv_ln2);
    __m256d rounded = _mm256_add_pd(t, round_magic);
    __m256d f = _mm256_sub_pd(t, _mm256_sub_pd(rounded, round_magic));

    __m256d f2 = _mm256_mul_pd(f, f);
    __m256d p01 = _mm256_fmadd_pd(f, c1, one);
    __m256d p23 = _mm256_fmadd_pd(f, c3, c2);
    __m256d p45 = _mm256_fmadd_pd(f, c5, c4);
    __m256d q0123 = _mm256_fmadd_pd(f2, p23, p01);
    __m256d q456 = _mm256_fmadd_pd(f2, c6, p45);
    __m256d two_f = _mm256_fmadd_pd(_mm256_mul_pd(f2, f2), q456, q0123);

    __m256d two_k = _mm256_castsi256_pd(
        _mm256_slli_epi64(_mm256_castpd_si256(rounded), 52));

    return _mm256_mul_pd(two_f, two_k);
}

static inline double sum_lanes(__m256d v)
{
    __m128d lo = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_pd(lo, _mm_shuffle_pd(lo, lo, 1)));
}

static inline double max_lanes(__m256d v)
{
    __m128d lo = _mm_max_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_max_pd(lo, _mm_shuffle_pd(lo, lo, 1)));
}

/**
 * @brief Find the first index holding `value`, which must be present.
 *
 * Tracking the index inside the main loop costs a compare and two blends per
 * block. Carrying only the maximum and finding it afterwards is cheaper: the
 * loop pays one max, and this scan reads a single array and stops early.
 */
static inline size_t find_value(const double *values, size_t n_padded, double value)
{
    const __m256d target = _mm256_set1_pd(value);

    for (size_t i = 0; i < n_padded; i += 4)
    {
        int mask = _mm256_movemask_pd(
            _mm256_cmp_pd(_mm256_loadu_pd(values + i), target, _CMP_EQ_OQ));

        if (mask)
        {
            size_t lane = 0;
            while (!(mask & (1 << lane)))
                lane++;
            return i + lane;
        }
    }
    return 0;
}

/*=============================================================================
 * THE RUNS OF THE LAST SLOT
 *
 * Two runs are kept apart from the arrays. Their counts are not indices into
 * the tables, so they cannot go through the vector loop, and they are scored
 * here from the counts themselves. It is two runs per step however long they
 * get, so what matters is that the result stays exact as a count grows without
 * limit.
 *=============================================================================*/

/** @brief ln(a) - ln(b) for positive a and b, absolute error about 4e-11. */
static inline double ln_quotient(double a, double b)
{
    const __m256d ln = log_avx2(_mm256_set_pd(1.0, 1.0, b, a));
    const __m128d low = _mm256_castpd256_pd128(ln);

    return _mm_cvtsd_f64(_mm_sub_sd(low, _mm_unpackhi_pd(low, low)));
}

/**
 * @brief ln(β_new / β) for both runs, where β_new = β + added and added ≥ 0.
 *        Relative error about 5e-11.
 *
 * ln p multiplies this by α, which has no upper limit here. An absolute error
 * would be magnified by as much, so the difference of two logs that serves the
 * vector loop will not do: the error has to shrink with the result.
 *
 * ln(β_new / β) = 2·atanh(s) with s = added / (β + β_new), and forming s loses
 * nothing however small `added` is. While β grows by less than a factor of √2,
 * s stays within the range log_avx2() gives its own series, so the same six
 * terms are enough. A larger step is an outlier for a run this long, the result
 * is no longer small, and the difference of two logs is accurate again.
 */
static inline __m128d ln_growth(__m128d beta, __m128d beta_new, __m128d added)
{
    const __m128d largest_s = _mm_set1_pd(0.1715728752538099);  /* (√2 - 1) / (√2 + 1) */
    const __m128d s = _mm_div_pd(added, _mm_add_pd(beta, beta_new));
    const __m128d s2 = _mm_mul_pd(s, s);

    /* 2·atanh(s) / s = 2 + 2s²/3 + 2s⁴/5 + 2s⁶/7 + 2s⁸/9 + 2s¹⁰/11 */
    __m128d p = _mm_set1_pd(2.0 / 11.0);
    p = _mm_fmadd_pd(p, s2, _mm_set1_pd(2.0 / 9.0));
    p = _mm_fmadd_pd(p, s2, _mm_set1_pd(2.0 / 7.0));
    p = _mm_fmadd_pd(p, s2, _mm_set1_pd(2.0 / 5.0));
    p = _mm_fmadd_pd(p, s2, _mm_set1_pd(2.0 / 3.0));
    p = _mm_fmadd_pd(p, s2, _mm_set1_pd(2.0));

    __m128d growth = _mm_mul_pd(s, p);

    /* "Not at most the largest", so that an s which is not a number, from a β
     * that has overflowed, takes the other way as well */
    const int large = _mm_movemask_pd(_mm_cmp_pd(s, largest_s, _CMP_NLE_UQ));

    if (large)
    {
        double value[2], from[2], to[2];

        _mm_storeu_pd(value, growth);
        _mm_storeu_pd(from, beta);
        _mm_storeu_pd(to, beta_new);

        for (int k = 0; k < 2; k++)
            if (large & (1 << k))
                value[k] = ln_quotient(to[k], from[k]);

        growth = _mm_loadu_pd(value);
    }

    return growth;
}

/**
 * @brief Score x under the two runs of the last slot, and update them.
 *
 * The density is the one every other run gets,
 *
 *   ln p(x) = K(c) + α·(ln β - ln β_new) - ½·ln β_new
 *
 * with κ, α and K taken from the run's own count c, not from a table. For K it
 * needs ln Γ(α+½) - ln Γ(α). Two calls to lgamma would be slow and, at large α,
 * wrong in the digits that matter, because each result is huge and their
 * difference is not. Its series in 1/α has neither problem:
 *
 *   ln Γ(α+½) - ln Γ(α) = ½·ln α - 1/(8α) + 1/(192α³) - 1/(640α⁵)
 *                         + 17/(14336α⁷) - 31/(18432α⁹) + ...
 *
 * The capacity is at least 32, so these runs have 31 observations or more and α
 * is above 15.5. From there on these five terms are within 4e-16 of the exact
 * value. The ½·ln α joins the other logarithms of K, which leaves one quotient
 * per run to take the log of.
 *
 * The two runs are the two lanes of every vector here, so the second costs
 * little more than the first. They share one call of the log and one of the exp.
 *
 * Not inlined, on purpose. Inlined, it changes the stack frame and the code of
 * bocpd_ultra_step(), and a step on a stream that never gets here measured
 * slower at some sizes.
 *
 * @param density  Receives p(x | run) for each run, within the limits of
 *                 exp_avx2()
 */
static NEVER_INLINE void step_tails(bocpd_asm_t *b, double x, double density[2])
{
    const __m128d one = _mm_set1_pd(1.0);
    const __m128d half = _mm_set1_pd(0.5);

    const __m128d count = _mm_set_pd((double)b->tail[1].count, (double)b->tail[0].count);
    const __m128d kappa = _mm_add_pd(_mm_set1_pd(b->prior.kappa0), count);
    const __m128d alpha = _mm_fmadd_pd(half, count, _mm_set1_pd(b->prior.alpha0));
    const __m128d mu = _mm_set_pd(b->tail[1].mu, b->tail[0].mu);
    const __m128d beta = _mm_set_pd(b->tail[1].beta, b->tail[0].beta);

    /* The update every run gets: 1/(κ+1) scales z in μ, κ/(2(κ+1)) scales z² in β */
    const __m128d mu_gain = _mm_div_pd(one, _mm_add_pd(kappa, one));
    const __m128d beta_gain = _mm_mul_pd(_mm_mul_pd(half, kappa), mu_gain);
    const __m128d z = _mm_sub_pd(_mm_set1_pd(x), mu);
    const __m128d added = _mm_mul_pd(beta_gain, _mm_mul_pd(z, z));
    const __m128d beta_new = _mm_add_pd(beta, added);
    const __m128d mu_new = _mm_fmadd_pd(z, mu_gain, mu);

    _mm_storel_pd(&b->tail[0].mu, mu_new);
    _mm_storeh_pd(&b->tail[1].mu, mu_new);
    _mm_storel_pd(&b->tail[0].beta, beta_new);
    _mm_storeh_pd(&b->tail[1].beta, beta_new);

    /* ln Γ(α+½) - ln Γ(α) - ½·ln α */
    const __m128d r = _mm_div_pd(one, alpha);
    const __m128d r2 = _mm_mul_pd(r, r);
    __m128d series = _mm_set1_pd(-31.0 / 18432.0);

    series = _mm_fmadd_pd(series, r2, _mm_set1_pd(17.0 / 14336.0));
    series = _mm_fmadd_pd(series, r2, _mm_set1_pd(-1.0 / 640.0));
    series = _mm_fmadd_pd(series, r2, _mm_set1_pd(1.0 / 192.0));
    series = _mm_fmadd_pd(series, r2, _mm_set1_pd(-1.0 / 8.0));
    series = _mm_mul_pd(series, r);

    /* ln p = ½·(ln scale - ln β_new) + series - α·ln(β_new / β),
     * with scale = α·κ / (2π(κ+1)) */
    const __m128d scale = _mm_mul_pd(_mm_mul_pd(alpha, kappa),
                                     _mm_mul_pd(mu_gain, _mm_set1_pd(0.5 / M_PI)));
    const __m256d ln =
        log_avx2(_mm256_insertf128_pd(_mm256_castpd128_pd256(scale), beta_new, 1));
    const __m128d ln_p = _mm_add_pd(
        _mm_mul_pd(half, _mm_sub_pd(_mm256_castpd256_pd128(ln),
                                    _mm256_extractf128_pd(ln, 1))),
        _mm_fnmadd_pd(alpha, ln_growth(beta, beta_new, added), series));

    /* The upper lanes repeat the lower ones, so that the exp is given nothing
     * out of the ordinary */
    const __m256d p =
        exp_avx2(_mm256_insertf128_pd(_mm256_castpd128_pd256(ln_p), ln_p, 1));

    _mm_storeu_pd(density, _mm256_castpd256_pd128(p));

    /* An observation too large to square has overflowed β, as it does in every
     * other run. Such a run gets the least density there is, now and from here
     * on. */
    for (int k = 0; k < 2; k++)
        if (!is_finite(b->tail[k].beta))
            density[k] = 1e-300;
}

/** @brief The run at index i of the state arrays, as one kept apart from them. */
static inline bocpd_tail_t run_at(const bocpd_asm_t *b, size_t head, size_t i)
{
    bocpd_tail_t run;

    run.count = i;
    run.mu = b->mu[head + i];
    run.beta = b->beta[head + i];
    run.weight = b->weight[head + i];
    return run;
}

/** @brief Swap two runs unless the first is at least as probable. */
static inline void put_in_order(bocpd_tail_t *first, bocpd_tail_t *second)
{
    if (second->weight > first->weight)
    {
        const bocpd_tail_t held = *first;

        *first = *second;
        *second = held;
    }
}

/*=============================================================================
 * PUBLIC API
 *=============================================================================*/

/**
 * @brief Initialize a BOCPD detector.
 *
 * One allocation holds the tables and then the state arrays.
 *
 * @param b              Pointer to detector struct (caller-allocated)
 * @param hazard_lambda  Expected run length between changepoints (λ > 0)
 * @param prior          Prior distribution parameters (μ₀, κ₀, α₀, β₀)
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
 *
 * @return 0 on success, -1 on failure (invalid params or allocation failure)
 */
int bocpd_ultra_init(bocpd_asm_t *b, double hazard_lambda,
                     bocpd_prior_t prior, size_t max_run_length)
{
    if (!b || !config_is_valid(hazard_lambda, prior, max_run_length))
        return -1;

    memset(b, 0, sizeof(*b));

    size_t cap = round_capacity(max_run_length);
    size_t total = table_bytes(cap) + state_bytes(cap);

    uint8_t *mega = alloc_zeroed(total);
    if (!mega)
        return -1;

    build_tables((double *)mega, cap, prior);
    configure(b, hazard_lambda, prior, cap, (const double *)mega,
              (double *)(mega + table_bytes(cap)));
    start_fresh(b);

    b->mega = mega;
    b->mega_bytes = total;

    return 0;
}

/**
 * @brief Free all memory associated with a BOCPD detector.
 *
 * After calling this, the detector struct is zeroed and should not be used
 * until re-initialized with bocpd_ultra_init().
 *
 * @param b  Pointer to detector (NULL-safe)
 */
void bocpd_ultra_free(bocpd_asm_t *b)
{
    if (!b) return;

    free_aligned(b->mega);
    memset(b, 0, sizeof(*b));  /* Zero struct to catch use-after-free bugs */
}

/**
 * @brief Reset a detector to initial state without reallocating memory.
 *
 * The tables depend only on the prior, so this is O(1).
 *
 * @param b  Pointer to detector (NULL-safe)
 */
void bocpd_ultra_reset(bocpd_asm_t *b)
{
    if (!b) return;

    start_fresh(b);
}

/**
 * @brief Process a single observation.
 *
 * NON-FINITE OBSERVATIONS:
 * A NaN or infinity discards all history: the detector restarts from the prior
 * and reports run length 0 with p_changepoint = 1, as though a changepoint had
 * just happened. It has to be a special case. Left to the arithmetic, a NaN with
 * its sign bit set (what x86 produces for 0.0 / 0.0) or two infinities in a row
 * give the runs that absorbed them a huge density instead of a tiny one, and
 * those runs outweigh every new one from then on.
 *
 * A finite observation too large to square needs no special case. It overflows
 * β in every run, their densities fall below 1e-150, and the run started by that
 * step takes over on the next ordinary observation.
 *
 * @param b  Pointer to detector (NULL-safe)
 * @param x  New observation value
 */
void bocpd_ultra_step(bocpd_asm_t *b, double x)
{
    if (!b) return;

    if (!is_finite(x))
    {
        const size_t t = b->t;

        start_fresh(b);
        b->t = t + 1;
        b->p_changepoint = 1.0;
        return;
    }

    const size_t cap = b->capacity;
    const size_t n = b->active_len;
    const size_t n_padded = (n + 3) & ~(size_t)3;
    const size_t head = b->head;

    double *const mu = b->mu + head;
    double *const beta = b->beta + head;
    double *const ln_beta = b->ln_beta + head;
    double *const weight = b->weight + head;

    const double *const log_norm = b->tbl_log_norm;
    const double *const alpha = b->tbl_alpha;
    const double *const beta_gain = b->tbl_beta_gain;
    const double *const mu_gain = b->tbl_mu_gain;

    /* The other state in these lanes is stale, but a zero weight keeps it out of
     * every sum: exp() is clamped, so the product is always a finite 0. */
    for (size_t i = n; i < n_padded; i++)
        weight[i] = 0.0;

    /*
     * Once the last slot is in use, its two runs are scored on their own. The
     * slot's weight is the sum of theirs, and with that set to zero the slot is
     * one more lane of padding to the loop below.
     *
     * They are scored before the loop, not after. Their arithmetic is one long
     * chain that shares nothing with the loop, so the processor works through it
     * while the loop runs. After the loop, the step would have to wait for it.
     */
    const int slot_in_use = b->tail[0].count != 0;
    double tail_joint[2] = {0.0, 0.0};

    if (slot_in_use)
    {
        double density[2];

        step_tails(b, x, density);
        tail_joint[0] = b->tail[0].weight * b->inv_total * density[0];
        tail_joint[1] = b->tail[1].weight * b->inv_total * density[1];
        weight[cap - 1] = 0.0;
    }

    const __m256d x_vec = _mm256_set1_pd(x);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d inv_total = _mm256_set1_pd(b->inv_total);
    const __m256d omh = _mm256_set1_pd(b->one_minus_h);

    __m256d sum_acc = _mm256_setzero_pd();
    __m256d best_acc = _mm256_setzero_pd();

    /*
     * Each block of run lengths goes through two loops, not one. Fused, an
     * iteration is a single dependency chain through the divide and both
     * polynomials, long enough that the processor keeps only a few iterations in
     * flight at once. Ending the first loop at ln p roughly halves the chain, so
     * more iterations overlap, and that outweighs the store and reload it adds: a
     * step takes a fifth to a quarter less time.
     *
     * Working in blocks keeps the buffer between the loops small enough to live
     * on the stack and stay in the L1 cache. Of 32 to 256 run lengths per block,
     * 64 measured fastest, by a few percent.
     */
    enum { BLOCK = 64 };

    /* Aligned by hand, because MinGW GCC before 16 cannot align the stack past 16
     * bytes. A double array is 8-byte aligned, so 3 spare entries are enough. */
    double ln_p_storage[BLOCK + 3];
    double *const ln_p_block =
        (double *)(((uintptr_t)ln_p_storage + 31) & ~(uintptr_t)31);

    for (size_t start = 0; start < n_padded; start += BLOCK)
    {
        const size_t end = (n_padded - start < BLOCK) ? n_padded : start + BLOCK;

        /* Update each run's posterior and score x under it. Index i has c = i
         * observations, so the tables and the state line up. */
        for (size_t i = start; i < end; i += 4)
        {
            __m256d mu_old = _mm256_loadu_pd(mu + i);
            __m256d z = _mm256_sub_pd(x_vec, mu_old);

            __m256d beta_new = _mm256_fmadd_pd(_mm256_load_pd(beta_gain + i),
                                               _mm256_mul_pd(z, z),
                                               _mm256_loadu_pd(beta + i));
            __m256d ln_beta_new = log_avx2(beta_new);

            /* ln p = K + α·(ln β - ln β_new) - ½·ln β_new */
            __m256d ln_p = _mm256_fmadd_pd(
                _mm256_load_pd(alpha + i),
                _mm256_sub_pd(_mm256_loadu_pd(ln_beta + i), ln_beta_new),
                _mm256_fnmadd_pd(half, ln_beta_new, _mm256_load_pd(log_norm + i)));

            _mm256_store_pd(ln_p_block + (i - start), ln_p);
            _mm256_storeu_pd(mu + i,
                             _mm256_fmadd_pd(z, _mm256_load_pd(mu_gain + i), mu_old));
            _mm256_storeu_pd(beta + i, beta_new);
            _mm256_storeu_pd(ln_beta + i, ln_beta_new);
        }

        /* P(r, x) = P(r) × p(x | r), normalizing last step's weights on the way */
        for (size_t i = start; i < end; i += 4)
        {
            __m256d joint = _mm256_mul_pd(
                _mm256_mul_pd(_mm256_loadu_pd(weight + i), inv_total),
                exp_avx2(_mm256_load_pd(ln_p_block + (i - start))));
            __m256d growth = _mm256_mul_pd(joint, omh);

            sum_acc = _mm256_add_pd(sum_acc, joint);
            best_acc = _mm256_max_pd(best_acc, growth);

            _mm256_storeu_pd(weight + i, growth);
        }
    }

    const double slot_joint = tail_joint[0] + tail_joint[1];
    const double total = sum_lanes(sum_acc) + slot_joint;
    const double changepoint = total * b->hazard;
    const double best_growth = max_lanes(best_acc);
    const double slot_growth = slot_joint * b->one_minus_h;

    /* weight[i] just grew to run length i + 1. On stationary data the last slot
     * outweighs all of them, and then there is nothing to search for: it is
     * about to be at index cap. */
    size_t map;
    if (slot_growth > best_growth && slot_growth > changepoint)
        map = cap;
    else
        map = (best_growth > changepoint)
                  ? find_value(weight, n_padded, best_growth) + 1
                  : 0;

    /* Make room for the new hypothesis, which goes just below the head */
    size_t new_head;
    if (head == 0)
    {
        /* Back up to where the head started. The two ranges overlap whenever
         * more run lengths are alive than there is head room. */
        const size_t room = head_room(cap);
        const size_t bytes = n * sizeof(double);

        memmove(b->mu + room, b->mu, bytes);
        memmove(b->beta + room, b->beta, bytes);
        memmove(b->ln_beta + room, b->ln_beta, bytes);
        memmove(b->weight + room, b->weight, bytes);
        new_head = room - 1;
    }
    else
    {
        new_head = head - 1;
    }

    b->head = new_head;
    b->mu[new_head] = b->prior.mu0;
    b->beta[new_head] = b->prior.beta0;
    b->ln_beta[new_head] = b->ln_beta0;

    double *const w = b->weight + new_head;
    w[0] = changepoint;

    size_t new_len = n + 1;
    int slot_kept = 0;

    if (new_len > cap)
    {
        /*
         * Every run of cap - 1 observations or more shares the last slot, and
         * two of them are kept. The run now at index cap - 1 has just got there.
         * With it are the two that were in the slot already or, the first time,
         * the run at index cap, which was at the last index a step ago.
         */
        bocpd_tail_t run[3];
        int n_runs = 0;

        if (slot_in_use)
        {
            for (int k = 0; k < 2; k++)
            {
                run[n_runs] = b->tail[k];
                run[n_runs].count++;
                run[n_runs].weight = tail_joint[k] * b->one_minus_h;
                n_runs++;
            }
        }
        else
        {
            run[n_runs++] = run_at(b, new_head, cap);
        }
        run[n_runs++] = run_at(b, new_head, cap - 1);

        /* The more probable first. Runs of equal weight keep their order. */
        put_in_order(&run[0], &run[1]);
        if (n_runs == 3)
        {
            put_in_order(&run[1], &run[2]);
            put_in_order(&run[0], &run[1]);

            /* The third is merged into the most probable */
            run[0].weight += run[2].weight;
        }

        b->tail[0] = run[0];
        b->tail[1] = run[1];
        w[cap - 1] = run[0].weight + run[1].weight;
        new_len = cap;
        slot_kept = 1;

        /* The slot can now be the most likely where none of its runs was before */
        if (map >= cap - 1 || w[cap - 1] > (map == 0 ? changepoint : best_growth))
            map = cap - 1;
    }

    /*
     * `kept` tracks the sum of what survives, so the probabilities still add to
     * 1 after anything is dropped. It cannot cancel away, since it always
     * contains the changepoint term, hazard × total.
     */
    double kept = total;
    const double cutoff = b->trunc_thresh * kept;

    while (new_len > 1 && w[new_len - 1] < cutoff)
    {
        new_len--;
        kept -= w[new_len];
    }

    /* The runs of the last slot go when it does */
    if (slot_kept && new_len < cap)
    {
        b->tail[0].count = 0;
        b->tail[1].count = 0;
        slot_kept = 0;
    }

    /* Truncation reaches the most likely run only when more than a million run
     * lengths share the probability, each with less than the cutoff */
    if (map >= new_len)
    {
        map = 0;
        for (size_t i = 1; i < new_len; i++)
            if (w[i] > w[map])
                map = i;
    }

    const double inv_kept = 1.0 / kept;
    const size_t short_runs = new_len < 5 ? new_len : 5;
    double short_mass = 0.0;
    for (size_t i = 0; i < short_runs; i++)
        short_mass += w[i];

    b->active_len = new_len;
    b->inv_total = inv_kept;
    b->t++;
    b->p_changepoint = short_mass * inv_kept;

    /* The last slot is reported by the length of its more probable run, which is
     * not the slot's index */
    b->map_runlength = (slot_kept && map == cap - 1) ? b->tail[0].count : map;
    b->predictive = total;
}

/**
 * @brief Copy the normalized run-length distribution.
 *
 * Weights are stored unnormalized, offset by the head, so this is the only
 * correct way to read them. When every run length is in use, the last entry
 * stands for all runs of that length or more.
 *
 * @param b        Pointer to detector
 * @param out      Receives P(run length = i) at out[i]
 * @param max_len  Capacity of out
 *
 * @return Number of entries written: the smaller of max_len and active_len
 */
size_t bocpd_ultra_get_posterior(const bocpd_asm_t *b, double *out, size_t max_len)
{
    if (!b || !out)
        return 0;

    size_t n = b->active_len < max_len ? b->active_len : max_len;
    const double *w = b->weight + b->head;

    for (size_t i = 0; i < n; i++)
        out[i] = w[i] * b->inv_total;

    return n;
}

/*=============================================================================
 * POOL ALLOCATOR
 *
 * WHY A POOL ALLOCATOR?
 * ---------------------
 * With thousands of detectors, separate allocations fragment the heap, add
 * thousands of aligned-malloc calls, and scatter state across pages, which
 * pressures the TLB. A pool makes one allocation and carves it up.
 *
 * Detectors in a pool share a prior, and the tables depend only on the prior and
 * capacity, so one read-only copy serves all of them. Besides saving memory, that
 * keeps the tables resident in cache while the loop moves between detectors.
 *
 * POOL MEMORY LAYOUT:
 * -------------------
 *   Offset 0:             Array of bocpd_asm_t structs
 *   Then:                 Shared tables
 *   Then:                 Detector 0's state arrays
 *   + bytes_per_detector: Detector 1's state arrays
 *   ...
 *
 * Pool detectors have mega = NULL. They don't own their memory, the pool does.
 * Do NOT call bocpd_ultra_free() on them; use bocpd_pool_free().
 *=============================================================================*/

/**
 * @brief Initialize a pool of BOCPD detectors.
 *
 * Allocates memory for all detectors in a single contiguous block and
 * initializes each detector with the same configuration.
 *
 * @param pool           Pointer to pool struct (caller-allocated)
 * @param n_detectors    Number of detectors to create
 * @param hazard_lambda  Expected run length between changepoints (shared by all)
 * @param prior          Prior distribution parameters (shared by all)
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
 *
 * @return 0 on success, -1 on failure
 */
int bocpd_pool_init(bocpd_pool_t *pool, size_t n_detectors,
                    double hazard_lambda, bocpd_prior_t prior,
                    size_t max_run_length)
{
    if (!pool || n_detectors == 0 ||
        !config_is_valid(hazard_lambda, prior, max_run_length))
        return -1;

    memset(pool, 0, sizeof(*pool));

    size_t cap = round_capacity(max_run_length);
    size_t bytes_per_detector = state_bytes(cap);

    /* More detectors than a size_t can count the bytes of */
    if (n_detectors > (SIZE_MAX - table_bytes(cap) - 64) /
                          (sizeof(bocpd_asm_t) + bytes_per_detector))
        return -1;

    /* Keep what follows the struct array 64-byte aligned */
    size_t struct_size = (n_detectors * sizeof(bocpd_asm_t) + 63) & ~(size_t)63;
    size_t total = struct_size + table_bytes(cap) + n_detectors * bytes_per_detector;

    uint8_t *mega = alloc_zeroed(total);
    if (!mega)
        return -1;

    double *tables = (double *)(mega + struct_size);
    uint8_t *state_base = mega + struct_size + table_bytes(cap);

    pool->pool = mega;
    pool->pool_size = total;
    pool->detectors = (bocpd_asm_t *)mega;
    pool->n_detectors = n_detectors;
    pool->bytes_per_detector = bytes_per_detector;

    build_tables(tables, cap, prior);

    for (size_t d = 0; d < n_detectors; d++)
    {
        bocpd_asm_t *b = &pool->detectors[d];

        configure(b, hazard_lambda, prior, cap, tables,
                  (double *)(state_base + d * bytes_per_detector));
        start_fresh(b);
    }

    return 0;
}

/**
 * @brief Free the entire pool and all its detectors.
 *
 * After calling this, all detector pointers obtained from bocpd_pool_get()
 * become invalid.
 *
 * @param pool  Pointer to pool (NULL-safe)
 */
void bocpd_pool_free(bocpd_pool_t *pool)
{
    if (!pool) return;

    free_aligned(pool->pool);
    memset(pool, 0, sizeof(*pool));
}

/**
 * @brief Reset all detectors in the pool to initial state.
 *
 * @param pool  Pointer to pool (NULL-safe)
 */
void bocpd_pool_reset(bocpd_pool_t *pool)
{
    if (!pool) return;

    for (size_t d = 0; d < pool->n_detectors; d++)
        bocpd_ultra_reset(&pool->detectors[d]);
}

/**
 * @brief Get a pointer to a specific detector in the pool.
 *
 * The returned pointer is valid until bocpd_pool_free() is called. Use it with
 * bocpd_ultra_step() just like an individually allocated detector.
 *
 * Thread safety: Different detectors can be accessed from different threads
 * concurrently without synchronization; the tables they share are read-only.
 * Accessing the SAME detector from multiple threads requires external
 * synchronization.
 *
 * @param pool   Pointer to pool
 * @param index  Detector index (0 to n_detectors-1)
 *
 * @return Pointer to detector, or NULL if index out of bounds
 */
bocpd_asm_t *bocpd_pool_get(bocpd_pool_t *pool, size_t index)
{
    if (!pool || index >= pool->n_detectors)
        return NULL;
    return &pool->detectors[index];
}

/*=============================================================================
 * GRID OF DETECTORS
 *
 * WHY A GRID?
 * -----------
 * beta0 says how much variance a new run is expected to have, and the right
 * value depends on the units and the volatility of the data. A grid takes the
 * guessing out. It runs several detectors on one stream, alike except for
 * beta0, and scores each by the probability density it gave every observation
 * before seeing it.
 *
 * The logarithms of those densities add up to the log likelihood of the stream
 * under that detector's prior, so the highest score belongs to the prior that
 * explains the data best.
 *
 * WHY IT IS A POOL
 * ----------------
 * The tables depend on kappa0 and alpha0 only. Detectors that differ in beta0
 * can share one copy, so a grid is a pool whose detectors start their runs from
 * different values.
 *=============================================================================*/

/* Scores are updated four at a time, so their array is padded to a multiple of 4 */
static size_t score_slots(size_t n_detectors)
{
    return (n_detectors + 3) & ~(size_t)3;
}

/* Before any observation, the detector to read is the one given the caller's guess */
static size_t middle_of(size_t n_detectors)
{
    return (n_detectors - 1) / 2;
}

/**
 * @brief Initialize a grid of detectors that differ only in beta0.
 *
 * @param grid           Pointer to grid struct (caller-allocated)
 * @param n_detectors    Number of values of beta0 to try
 * @param beta0_ratio    Factor between neighbouring values of beta0 (above 1)
 * @param hazard_lambda  Expected run length between changepoints (shared by all)
 * @param prior          Prior parameters; beta0 is the middle of the grid
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
 *
 * @return 0 on success, -1 on failure
 */
int bocpd_grid_init(bocpd_grid_t *grid, size_t n_detectors, double beta0_ratio,
                    double hazard_lambda, bocpd_prior_t prior,
                    size_t max_run_length)
{
    if (!grid || !is_finite(beta0_ratio) || !(beta0_ratio > 1.0))
        return -1;

    memset(grid, 0, sizeof(*grid));

    if (bocpd_pool_init(&grid->pool, n_detectors, hazard_lambda, prior,
                        max_run_length) != 0)
        return -1;

    grid->score = alloc_zeroed(score_slots(n_detectors) * sizeof(double));
    if (!grid->score)
    {
        bocpd_grid_free(grid);
        return -1;
    }

    /* Detector i is (i - middle) steps of the ratio away from the caller's beta0 */
    const double middle = 0.5 * (double)(n_detectors - 1);

    for (size_t i = 0; i < n_detectors; i++)
    {
        bocpd_asm_t *b = &grid->pool.detectors[i];
        const double beta0 = prior.beta0 * pow(beta0_ratio, (double)i - middle);

        /* Too many detectors for this ratio: an end of the grid has left the
         * range of a double */
        if (!is_finite(beta0) || beta0 < DBL_MIN)
        {
            bocpd_grid_free(grid);
            return -1;
        }

        b->prior.beta0 = beta0;
        b->ln_beta0 = ln_beta_of_new_run(beta0);
        start_fresh(b);
    }

    grid->n_detectors = n_detectors;
    grid->best = middle_of(n_detectors);

    return 0;
}

/**
 * @brief Free the grid and all its detectors.
 *
 * @param grid  Pointer to grid (NULL-safe)
 */
void bocpd_grid_free(bocpd_grid_t *grid)
{
    if (!grid) return;

    bocpd_pool_free(&grid->pool);
    free_aligned(grid->score);
    memset(grid, 0, sizeof(*grid));
}

/**
 * @brief Reset every detector and every score, keeping each detector's beta0.
 *
 * @param grid  Pointer to grid (NULL-safe)
 */
void bocpd_grid_reset(bocpd_grid_t *grid)
{
    if (!grid || grid->n_detectors == 0) return;

    bocpd_pool_reset(&grid->pool);
    memset(grid->score, 0, score_slots(grid->n_detectors) * sizeof(double));
    grid->best = middle_of(grid->n_detectors);
}

/**
 * @brief Give one observation to every detector and update the scores.
 *
 * A detector that restarts on a non-finite observation reports a predictive of
 * 1, whose logarithm is 0, so such an observation leaves every score as it was.
 *
 * @param grid  Pointer to grid (NULL-safe)
 * @param x     New observation value
 */
void bocpd_grid_step(bocpd_grid_t *grid, double x)
{
    if (!grid || grid->n_detectors == 0) return;

    const size_t n = grid->n_detectors;
    bocpd_asm_t *const detectors = grid->pool.detectors;
    double *const score = grid->score;

    for (size_t i = 0; i < n; i += 4)
    {
        /* Lanes past the last detector hold 1, whose logarithm adds nothing */
        double density[4] = {1.0, 1.0, 1.0, 1.0};

        for (size_t k = 0; k < 4 && i + k < n; k++)
        {
            bocpd_ultra_step(&detectors[i + k], x);
            density[k] = detectors[i + k].predictive;
        }

        _mm256_storeu_pd(score + i,
                         _mm256_add_pd(_mm256_loadu_pd(score + i),
                                       log_avx2(_mm256_loadu_pd(density))));
    }

    /* On a tie the detector already being read stays the one to read */
    size_t best = grid->best;
    for (size_t i = 0; i < n; i++)
        if (score[i] > score[best])
            best = i;

    grid->best = best;
}
