/**
 * @file bocpd_asm.h
 * @brief Ultra-Optimized Bayesian Online Changepoint Detection - Public API
 * @version 4.0 - Single-Pass Core
 *
 * =============================================================================
 * OVERVIEW
 * =============================================================================
 *
 * This header provides the public interface for a high-performance BOCPD
 * (Bayesian Online Changepoint Detection) implementation. BOCPD detects
 * abrupt changes in the statistical properties of streaming time series data.
 *
 * KEY FEATURES:
 * - AVX2 SIMD acceleration (processes 4 run lengths per iteration)
 * - Single pass per observation: one log and one exp per run length, no lgamma
 * - Pool allocator for multi-detector scenarios (10,000+ detectors)
 * - About 1.5 ns per active run length per observation on a modern Intel CPU
 *
 * =============================================================================
 * QUICK START
 * =============================================================================
 *
 * SINGLE DETECTOR:
 * @code
 *     #include "bocpd_asm.h"
 *
 *     // Configure prior (weakly informative)
 *     bocpd_prior_t prior = {
 *         .mu0    = 0.0,    // Prior mean (set to expected data mean)
 *         .kappa0 = 1.0,    // Prior mean confidence (1 = weak)
 *         .alpha0 = 1.0,    // Prior variance shape (1 = weak)
 *         .beta0  = 1.0     // Prior variance rate
 *     };
 *
 *     // Create detector
 *     bocpd_asm_t detector;
 *     int ret = bocpd_ultra_init(&detector,
 *                                100.0,   // Expected run length between changes
 *                                prior,
 *                                1024);   // Max run length to track
 *     if (ret != 0) { handle_error(); }
 *
 *     // Process observations
 *     for (size_t i = 0; i < n_observations; i++) {
 *         bocpd_ultra_step(&detector, data[i]);
 *
 *         // Check for changepoint
 *         if (detector.p_changepoint > 0.5) {
 *             printf("Changepoint detected at t=%zu, confidence=%.2f%%\n",
 *                    i, detector.p_changepoint * 100);
 *         }
 *     }
 *
 *     bocpd_ultra_free(&detector);
 * @endcode
 *
 * MULTIPLE DETECTORS (e.g., monitoring 10,000 sensors):
 * @code
 *     bocpd_pool_t pool;
 *     bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
 *
 *     bocpd_pool_init(&pool, 10000, 100.0, prior, 256);
 *
 *     for (size_t t = 0; t < n_timesteps; t++) {
 *         for (size_t d = 0; d < 10000; d++) {
 *             bocpd_asm_t *det = bocpd_pool_get(&pool, d);
 *             bocpd_ultra_step(det, sensor_data[d][t]);
 *
 *             if (det->p_changepoint > 0.5) {
 *                 printf("Sensor %zu: changepoint at t=%zu\n", d, t);
 *             }
 *         }
 *     }
 *
 *     bocpd_pool_free(&pool);
 * @endcode
 *
 * =============================================================================
 * ALGORITHM BACKGROUND
 * =============================================================================
 *
 * BOCPD (Adams & MacKay, 2007) maintains a probability distribution over
 * "run lengths" — how many observations since the last changepoint.
 *
 * At each timestep, the algorithm:
 *   1. Computes P(observation | run_length) using Student-t predictive
 *   2. Updates the run-length distribution
 *   3. Updates posterior parameters for each run-length hypothesis
 *
 * The output p_changepoint = P(run_length ≤ 4) indicates probability of
 * being within 4 observations of a changepoint.
 *
 * This implementation uses a Normal-Inverse-Gamma conjugate prior, which
 * assumes data between changepoints follows a Normal distribution with
 * unknown mean and variance.
 *
 * =============================================================================
 * CHOOSING PARAMETERS
 * =============================================================================
 *
 * HAZARD LAMBDA (expected run length):
 * - λ = 100  → Expect changepoint every ~100 observations (sensitive)
 * - λ = 1000 → Expect changepoint every ~1000 observations (conservative)
 * - Rule of thumb: Set to minimum expected segment length
 *
 * PRIOR PARAMETERS:
 * - mu0: Set to expected data mean, or 0 if unknown
 * - kappa0: Confidence in mu0 (0.1 = very weak, 10 = strong)
 * - alpha0: Usually 1-2; smaller = heavier tails in predictive
 * - beta0: Related to expected variance; beta0/alpha0 ≈ prior variance
 *
 * WEAK (NON-INFORMATIVE) PRIOR:
 *     bocpd_prior_t weak = {0.0, 0.1, 1.0, 1.0};
 *
 * STRONG PRIOR (if you know the data distribution):
 *     bocpd_prior_t strong = {
 *         .mu0    = known_mean,
 *         .kappa0 = 10.0,                    // Strong confidence in mean
 *         .alpha0 = 5.0,
 *         .beta0  = 5.0 * known_variance    // alpha * expected_variance
 *     };
 *
 * MAX RUN LENGTH:
 * - Set to maximum expected segment length + safety margin
 * - Will be rounded up to next power of 2
 * - Memory usage: about 25 KB per detector per 256 max run length (17 KB in a pool)
 *
 * =============================================================================
 * INTERPRETING OUTPUT
 * =============================================================================
 *
 * p_changepoint (double):
 *   Probability of being within 4 observations of a changepoint.
 *   - > 0.5: Likely recent changepoint
 *   - > 0.8: Strong evidence of changepoint
 *   - > 0.95: Very confident changepoint
 *
 * map_runlength (size_t):
 *   Most likely current run length (Maximum A Posteriori estimate).
 *   - Sudden drop to 0 indicates detected changepoint
 *   - Gradual increase during stable periods
 *
 * bocpd_ultra_get_posterior():
 *   Full probability distribution over run lengths.
 *   - out[0] = probability run length is 0 (changepoint at this observation)
 *   - out[k] = probability run length is k
 *   - Entries sum to 1
 *
 * RUN LENGTHS:
 *   Run length k means k observations in the current run. After the first
 *   observation the detector holds two hypotheses: that observation either
 *   started a run (run length 1) or was followed by a changepoint (run length 0).
 *
 * NON-FINITE OBSERVATIONS:
 *   A NaN or infinity discards all history. Every existing run absorbs it and
 *   gets almost no probability from then on, so the detector carries on as
 *   though a changepoint had just happened. Filter them first if a missing value
 *   should not count as one.
 *
 * =============================================================================
 * PERFORMANCE NOTES
 * =============================================================================
 *
 * THROUGHPUT (Intel i9-14900KF, one P-core):
 * - 64 active run lengths: ~8M observations/second
 * - 1000 active run lengths: ~650K observations/second
 *
 * MEMORY:
 * - Per detector: 64 bytes per capacity slot for state
 * - Tables: 32 bytes per capacity slot, one copy shared by a whole pool
 *
 * LATENCY:
 * - bocpd_ultra_step: ~0.12us at 64 active run lengths, ~1.5us at 1000
 * - Scales with active_len (truncated for negligible probabilities)
 *
 * SIMD REQUIREMENTS:
 * - AVX2 required (Haswell 2013+, Zen 2017+)
 * - FMA3 used for fused multiply-add
 *
 * MINGW GCC BEFORE 16:
 * - Build every AVX-enabled file that calls this library with
 *   -Wa,-muse-unaligned-vector-move. That includes your own code: the compiler
 *   can emit an aligned 32-byte store for a local bocpd_prior_t, which crashes
 *   at random because it cannot realign the Windows stack past 16 bytes.
 *
 * =============================================================================
 * THREAD SAFETY
 * =============================================================================
 *
 * - Different detectors: Thread-safe (the tables a pool shares are read-only)
 * - Same detector: NOT thread-safe (use external synchronization)
 * - Pool operations: Thread-safe for bocpd_pool_get() with different indices
 *
 * =============================================================================
 */

#ifndef BOCPD_ASM_H
#define BOCPD_ASM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*=============================================================================
 * PLATFORM-SPECIFIC MEMORY ALLOCATION
 *=============================================================================
 *
 * AVX2 requires 32-byte aligned memory for optimal performance.
 * Windows and POSIX have different aligned allocation APIs.
 *
 * Windows: _aligned_malloc(size, alignment) / _aligned_free(ptr)
 * POSIX:   aligned_alloc(alignment, size) / free(ptr)
 *          (Note: POSIX has alignment first, Windows has size first!)
 *
 * We provide a unified interface via these macros.
 *============================================================================*/

#ifdef _WIN32
#include <malloc.h>
#define aligned_alloc(align, size) _aligned_malloc((size), (align))
#define aligned_free(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
#define aligned_free(ptr) free(ptr)
#endif

/*=============================================================================
 * PRIOR PARAMETERS
 *=============================================================================
 *
 * The Normal-Inverse-Gamma prior encodes our beliefs about the data
 * distribution BEFORE seeing any observations.
 *
 * MATHEMATICAL INTERPRETATION:
 *
 * We model data as: x ~ Normal(μ, σ²)
 * With prior:       μ | σ² ~ Normal(μ₀, σ²/κ₀)
 *                   σ²     ~ Inverse-Gamma(α₀, β₀)
 *
 * The parameters mean:
 *   μ₀  = Our prior guess for the mean
 *   κ₀  = "Equivalent sample size" for the mean (confidence)
 *   α₀  = Shape of variance prior (controls tail heaviness)
 *   β₀  = Rate of variance prior (β₀/α₀ ≈ prior variance guess)
 *
 * PRACTICAL GUIDANCE:
 *
 * SCENARIO: Monitoring server response times (typically 50-200ms, σ ≈ 30ms)
 *   prior = {
 *       .mu0    = 100.0,   // Expected mean ~100ms
 *       .kappa0 = 2.0,     // Moderate confidence
 *       .alpha0 = 3.0,
 *       .beta0  = 3.0 * 900.0  // 3 * σ² = 3 * 30² = 2700
 *   };
 *
 * SCENARIO: Unknown data distribution (let data speak)
 *   prior = {
 *       .mu0    = 0.0,     // Will adapt quickly
 *       .kappa0 = 0.1,     // Very weak prior on mean
 *       .alpha0 = 1.0,     // Minimal prior on variance
 *       .beta0  = 1.0
 *   };
 *
 *============================================================================*/

/**
 * @brief Normal-Inverse-Gamma prior parameters.
 *
 * These parameters define the prior distribution over the unknown
 * mean and variance of data between changepoints.
 */
typedef struct bocpd_prior {
    double mu0;     /**< Prior mean. Set to expected data mean, or 0 if unknown. */
    double kappa0;  /**< Prior mean confidence. Higher = more confidence in mu0. 
                         Typical range: 0.1 (weak) to 10 (strong). */
    double alpha0;  /**< Variance shape parameter. Usually 1-2. 
                         Smaller values give heavier tails in predictive. */
    double beta0;   /**< Variance rate parameter. 
                         beta0/alpha0 ≈ prior guess for variance. */
} bocpd_prior_t;

/*=============================================================================
 * BOCPD DETECTOR STRUCTURE
 *=============================================================================
 *
 * This structure holds all state for a single BOCPD detector.
 *
 * WHAT IS STORED:
 * A run of c observations has κ = κ₀ + c and α = α₀ + c/2 whatever the data was,
 * so anything depending only on those is a table indexed by c, built once per
 * prior. Per run length, only μ, β, ln β and the weight remain.
 *
 * WHERE IT LIVES:
 * Run length i is at index head + i of each state array. A step grows every run
 * by moving the head down one slot, leaving the data where it is.
 *
 * READ ONLY THE PUBLIC OUTPUTS:
 * The weights are unnormalized and offset by the head, so read the distribution
 * through bocpd_ultra_get_posterior(). Fields under "Internal" may change.
 *
 *============================================================================*/

/**
 * @brief BOCPD detector.
 *
 * This structure is typically stack-allocated by the caller, then
 * initialized with bocpd_ultra_init(). The internal buffers are
 * heap-allocated.
 *
 * After use, call bocpd_ultra_free() to release memory.
 *
 * @note For pools of detectors, use bocpd_pool_t instead — it's more
 *       memory-efficient for large numbers of detectors.
 */
typedef struct bocpd_asm {
    /*-------------------------------------------------------------------------
     * Configuration (set once at init, read-only thereafter)
     *------------------------------------------------------------------------*/

    size_t capacity;       /**< Maximum run length (rounded to power of 2).
                                Memory allocated for this many run lengths. */

    double hazard;         /**< Hazard rate H = 1/λ. Probability of changepoint
                                at each timestep. Typically 0.001 to 0.1. */

    double one_minus_h;    /**< Precomputed 1 - H. Used in growth probability:
                                growth = P(continue) = (1-H) × joint_prob */

    double trunc_thresh;   /**< Truncation threshold (default 1e-6). Trailing run
                                lengths with probability below this are dropped. */

    bocpd_prior_t prior;   /**< Prior parameters. Copied at init time. */

    /*-------------------------------------------------------------------------
     * Outputs (updated after each bocpd_ultra_step)
     *------------------------------------------------------------------------*/

    size_t active_len;     /**< Number of active run lengths, 1 before the first
                                observation. Bounded by capacity and truncation. */

    size_t t;              /**< Current timestep (observation count). */

    size_t map_runlength;  /**< MAP (Maximum A Posteriori) run length.
                                The most likely current run length. */

    double p_changepoint;  /**< Changepoint probability: P(run length ≤ 4).
                                High value (>0.5) indicates recent changepoint. */

    /*-------------------------------------------------------------------------
     * Internal: per-count tables, indexed by observation count. Read-only, and
     * shared by every detector in a pool.
     *------------------------------------------------------------------------*/

    const double *tbl_log_norm;   /**< ln Γ(α+½) - ln Γ(α) - ½·ln(2π(κ+1)/κ) */
    const double *tbl_alpha;      /**< α */
    const double *tbl_beta_gain;  /**< κ / (2(κ+1)), scales z² in the β update */
    const double *tbl_mu_gain;    /**< 1 / (κ+1), scales z in the μ update */

    /*-------------------------------------------------------------------------
     * Internal: per-hypothesis state, indexed by head + run length
     *------------------------------------------------------------------------*/

    double *mu;            /**< Posterior mean. */
    double *beta;          /**< Posterior rate. */
    double *ln_beta;       /**< ln(beta), carried over from the previous step. */
    double *weight;        /**< Unnormalized run-length probability. */

    size_t head;           /**< Array index of run length 0. */
    double inv_total;      /**< 1 / sum of the active weights. */
    double ln_beta0;       /**< ln(prior.beta0), for each new hypothesis. */

    /*-------------------------------------------------------------------------
     * Memory Management
     *------------------------------------------------------------------------*/

    void *mega;            /**< Single allocation holding all buffers.
                                NULL for pool-allocated detectors. */

    size_t mega_bytes;     /**< Size of mega allocation in bytes.
                                0 for pool-allocated detectors. */

    /*-------------------------------------------------------------------------
     * Padding
     *
     * Rounds sizeof up to a multiple of 64 so that detectors in a pool (whose
     * base is 64-byte aligned) never share a cache line across threads.
     *
     * This is deliberately padding and NOT an aligned(64) attribute. An
     * over-aligned type lets the compiler emit aligned 32-byte moves against
     * this struct. Those fault for a detector held in a local on MinGW GCC,
     * which cannot realign a frame past 16 bytes, and for one obtained from
     * plain malloc() on any platform. The struct is never accessed by SIMD
     * code, so natural alignment is all it needs. Size is checked at compile
     * time in bocpd_ultra_opt_asm.c.
     *------------------------------------------------------------------------*/

    uint8_t reserved_pad[56];

} bocpd_asm_t;

/*=============================================================================
 * POOL ALLOCATOR
 *=============================================================================
 *
 * When monitoring many streams simultaneously (e.g., 10,000 sensors),
 * allocating each detector separately causes:
 *   1. Memory fragmentation (thousands of small allocations)
 *   2. TLB pressure (many different memory pages)
 *   3. Allocation overhead (thousands of malloc calls)
 *
 * The pool allocator solves this by making ONE large allocation and
 * carving it into pieces for each detector.
 *
 * MEMORY LAYOUT:
 *   +------------------------------------------------------------------+
 *   | bocpd_asm_t[0] | bocpd_asm_t[1] | ... | bocpd_asm_t[n-1]         |
 *   +------------------------------------------------------------------+
 *   | tables, one read-only copy shared by every detector              |
 *   +------------------------------------------------------------------+
 *   | detector 0 state arrays | detector 1 state arrays | ...         |
 *   +------------------------------------------------------------------+
 *
 * IMPORTANT: Pool detectors have mega = NULL. Do NOT call bocpd_ultra_free()
 * on them! Use bocpd_pool_free() to free the entire pool.
 *
 *============================================================================*/

/**
 * @brief Pool of BOCPD detectors with shared memory allocation.
 *
 * Use this when you need many detectors with the same configuration.
 * More memory-efficient than individual allocations.
 */
typedef struct bocpd_pool {
    void *pool;              /**< Single allocation for all detector memory. */
    size_t pool_size;        /**< Total bytes allocated. */
    bocpd_asm_t *detectors;  /**< Array of detector structs. */
    size_t n_detectors;      /**< Number of detectors in pool. */
    size_t bytes_per_detector; /**< Bytes of buffer space per detector. */
} bocpd_pool_t;

/*=============================================================================
 * PUBLIC API - SINGLE DETECTOR
 *============================================================================*/

/**
 * @brief Initialize a BOCPD detector.
 *
 * Allocates memory and configures the detector. After this call,
 * the detector is ready to process observations via bocpd_ultra_step().
 *
 * @param b              Pointer to detector struct (caller-allocated)
 * @param hazard_lambda  Expected run length between changepoints (λ > 0).
 *                       Hazard rate H = 1/λ.
 * @param prior          Prior distribution parameters
 * @param max_run_length Maximum run length to track (rounded to power of 2)
 *
 * @return 0 on success, -1 on failure: hazard_lambda, kappa0, alpha0 or beta0
 *         not positive, max_run_length below 16, or allocation failure
 *
 * @note max_run_length should be larger than the longest expected segment.
 *       Memory usage scales linearly with max_run_length.
 */
int bocpd_ultra_init(bocpd_asm_t *b, double hazard_lambda,
                     bocpd_prior_t prior, size_t max_run_length);

/**
 * @brief Free all memory associated with a detector.
 *
 * After calling this, the detector is zeroed and must be re-initialized
 * before use.
 *
 * @param b  Pointer to detector (NULL-safe)
 *
 * @warning Do NOT call this on pool-allocated detectors! Use bocpd_pool_free().
 */
void bocpd_ultra_free(bocpd_asm_t *b);

/**
 * @brief Reset detector to initial state without reallocating.
 *
 * Useful for processing multiple independent time series with the
 * same configuration. Faster than free() + init().
 *
 * @param b  Pointer to detector (NULL-safe)
 */
void bocpd_ultra_reset(bocpd_asm_t *b);

/**
 * @brief Process a single observation.
 *
 * This is the main entry point. In one pass over the active run lengths, each
 * call computes the predictive probabilities, updates the run-length
 * distribution and updates the posterior parameters, then refreshes
 * active_len, p_changepoint and map_runlength.
 *
 * @param b  Pointer to detector (NULL-safe)
 * @param x  New observation value
 *
 * @note After this call, check b->p_changepoint for changepoint probability.
 */
void bocpd_ultra_step(bocpd_asm_t *b, double x);

/**
 * @brief Copy the normalized run-length distribution.
 *
 * @param b        Pointer to detector
 * @param out      Receives P(run length = i) at out[i]
 * @param max_len  Number of entries out can hold. active_len is always enough.
 *
 * @return Number of entries written, the smaller of max_len and active_len.
 *         0 if b or out is NULL.
 */
size_t bocpd_ultra_get_posterior(const bocpd_asm_t *b, double *out, size_t max_len);

/*=============================================================================
 * CONVENIENCE ACCESSORS
 *
 * These inline functions provide read-only access to detector state.
 * They're equivalent to direct field access but may be clearer in code.
 *============================================================================*/

/** @brief Get MAP (most likely) run length. */
static inline size_t bocpd_ultra_get_map(const bocpd_asm_t *b) { 
    return b->map_runlength; 
}

/** @brief Get current timestep (number of observations processed). */
static inline size_t bocpd_ultra_get_t(const bocpd_asm_t *b) { 
    return b->t; 
}

/** @brief Get changepoint probability P(run_length ≤ 4). */
static inline double bocpd_ultra_get_change_prob(const bocpd_asm_t *b) { 
    return b->p_changepoint; 
}

/*=============================================================================
 * PUBLIC API - POOL ALLOCATOR
 *============================================================================*/

/**
 * @brief Initialize a pool of BOCPD detectors.
 *
 * Creates n_detectors, all with the same configuration, in a single
 * contiguous memory allocation.
 *
 * @param pool           Pointer to pool struct (caller-allocated)
 * @param n_detectors    Number of detectors to create
 * @param hazard_lambda  Expected run length (shared by all detectors)
 * @param prior          Prior parameters (shared by all detectors)
 * @param max_run_length Maximum run length (rounded to power of 2)
 *
 * @return 0 on success, -1 on failure
 */
int bocpd_pool_init(bocpd_pool_t *pool, size_t n_detectors,
                    double hazard_lambda, bocpd_prior_t prior,
                    size_t max_run_length);

/**
 * @brief Free the entire pool.
 *
 * Releases the single allocation holding all detectors.
 * After this call, all detector pointers from bocpd_pool_get() are invalid.
 *
 * @param pool  Pointer to pool (NULL-safe)
 */
void bocpd_pool_free(bocpd_pool_t *pool);

/**
 * @brief Reset all detectors in the pool.
 *
 * Equivalent to calling bocpd_ultra_reset() on each detector.
 *
 * @param pool  Pointer to pool (NULL-safe)
 */
void bocpd_pool_reset(bocpd_pool_t *pool);

/**
 * @brief Get a detector from the pool.
 *
 * The returned pointer is valid until bocpd_pool_free() is called.
 *
 * @param pool   Pointer to pool
 * @param index  Detector index (0 to n_detectors-1)
 *
 * @return Pointer to detector, or NULL if index out of bounds
 *
 * @note Thread-safe: Different indices can be accessed from different threads.
 */
bocpd_asm_t *bocpd_pool_get(bocpd_pool_t *pool, size_t index);

#ifdef __cplusplus
}
#endif

#endif /* BOCPD_ASM_H */