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
 * - A little over 1 ns per active run length per observation on a modern Intel CPU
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
 *                                1024);   // Run lengths to track one by one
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
 * - alpha0: Usually 1-2; smaller = heavier tails in predictive. Keep it below
 *   about 10,000: the error in a log density grows with it, by up to 4e-11 × alpha0
 * - beta0: Related to expected variance; beta0/alpha0 ≈ prior variance
 * - If the scale of the data is not known in advance, a grid chooses beta0 from
 *   the data: see bocpd_grid_t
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
 * - The number of run lengths that each get a hypothesis of their own
 * - Runs that last longer are still followed, but only two of them: the two
 *   most probable, each with its true length and statistics. In practice that
 *   is the old run and the strongest newer one, so a long quiet stretch is not
 *   taken for a change, and a change too faint to show within the max run
 *   length can still win later
 * - What a smaller value gives up is every other candidate older than that,
 *   and with them some of the faintest changes
 * - Will be rounded up to a multiple of 8
 * - Memory usage: about 19 KB per detector per 256 max run length (11 KB in a pool)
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
 *   - Not limited by the max run length: a run that outlasts it goes on being
 *     counted, so this can exceed `capacity`
 *
 * predictive (double):
 *   Probability density the detector gave the latest observation before seeing
 *   it. Its logarithm, summed over a stream, is the log likelihood of that
 *   stream, which is how detectors with different priors are compared.
 *
 * bocpd_ultra_get_posterior():
 *   Full probability distribution over run lengths.
 *   - out[0] = probability run length is 0 (changepoint at this observation)
 *   - out[k] = probability run length is k
 *   - Entries sum to 1
 *   - There are never more than `capacity` entries. When all of them are in use,
 *     the last, out[capacity - 1], is the probability of every run of
 *     capacity - 1 observations or more. If that entry is the largest,
 *     map_runlength is the length of the more probable of the two runs kept
 *     there. The probability of the most likely run is therefore at index
 *     map_runlength, or at the last index if map_runlength is beyond it
 *
 * RUN LENGTHS:
 *   Run length k means k observations in the current run. After the first
 *   observation the detector holds two hypotheses: that observation either
 *   started a run (run length 1) or was followed by a changepoint (run length 0).
 *
 * NON-FINITE OBSERVATIONS:
 *   A NaN or infinity discards all history. The detector restarts from the prior
 *   and reports run length 0 with p_changepoint = 1, as though a changepoint had
 *   just happened. Filter them first if a missing value should not count as one.
 *
 * =============================================================================
 * PERFORMANCE NOTES
 * =============================================================================
 *
 * THROUGHPUT (Intel i9-14900KF, one P-core):
 * - 64 active run lengths: ~10M observations/second
 * - 1000 active run lengths: ~900K observations/second
 *
 * MEMORY:
 * - Per detector: 40 bytes per run length for state
 * - Tables: 32 bytes per run length, one copy shared by a whole pool
 *
 * LATENCY:
 * - bocpd_ultra_step: ~0.1us at 64 active run lengths, ~1.1us at 1000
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
 * @brief A run kept in the last slot, apart from the arrays.
 *
 * Internal. Every run of capacity - 1 observations or more shares the last
 * slot, and the detector keeps the two most probable of them. A count beyond
 * the tables is not an index into anything, so each carries its own.
 */
typedef struct bocpd_tail {
    size_t count;   /**< Observations in the run. 0 when the place is empty. */
    double mu;      /**< Posterior mean. */
    double beta;    /**< Posterior rate. */
    double weight;  /**< Unnormalized probability, on the scale of the detector's
                         `weight` array. */
} bocpd_tail_t;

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

    size_t capacity;       /**< Run lengths tracked one by one: the max run length
                                asked for, rounded up to a multiple of 8. Memory
                                is allocated for this many. */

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
                                The most likely current run length. Goes on
                                counting past capacity for a run that outlasts it. */

    double p_changepoint;  /**< Changepoint probability: P(run length ≤ 4).
                                High value (>0.5) indicates recent changepoint. */

    double predictive;     /**< Probability density the detector gave the latest
                                observation before seeing it. 1 before the first
                                observation and after a non-finite one. */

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
     * Internal: the two runs of the last slot, the more probable first. Both
     * are empty until every run length is in use. From then on the last slot of
     * `weight` holds the sum of their weights.
     *------------------------------------------------------------------------*/

    bocpd_tail_t tail[2];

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

    uint8_t reserved_pad[48];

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
 * GRID OF DETECTORS
 *=============================================================================
 *
 * beta0 says how much variance a new run is expected to have, and it is the
 * prior value that matters most. Several orders of magnitude too large, and the
 * detector can miss every change. As much too small, and it sees them late.
 *
 * A grid is for a stream whose scale is not known in advance. It runs several
 * detectors on the same observations, alike in everything but beta0, and scores
 * each by how well it predicted every observation before seeing it. The
 * detector with the best score is the one to read.
 *
 * THE SCORE:
 * score[i] is the sum, over the observations so far, of the logarithm of
 * detector i's `predictive`. That is the log likelihood of the stream under
 * detector i's prior, so the highest score belongs to the prior that explains
 * the data best. Every observation counts the same, however old it is.
 *
 * THE VALUES OF BETA0:
 * Detector i starts its runs from prior.beta0 × ratio^(i - (n - 1) / 2). The
 * middle of the grid is the value passed in, and neighbours differ by the
 * factor `ratio`. Five detectors a factor of 10 apart reach from a hundredth of
 * that value to a hundred times it. A grid can only choose among its own
 * values: if the right one lies outside, it settles on the nearest end.
 *
 * COST:
 * A step takes the time of n single detectors. The tables do not depend on
 * beta0, so the grid keeps one copy: 40 bytes per run length for each detector,
 * and 32 per run length once.
 *
 *============================================================================*/

/**
 * @brief Detectors on one stream that differ only in beta0, and their scores.
 */
typedef struct bocpd_grid {
    bocpd_pool_t pool;   /**< The detectors, in order of increasing beta0. */
    double *score;       /**< score[i]: log likelihood of the stream so far under
                              detector i. */
    size_t n_detectors;  /**< Number of detectors. */
    size_t best;         /**< Index of the detector with the highest score. Before
                              any observation, the middle of the grid. */
} bocpd_grid_t;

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
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
 *
 * @return 0 on success, -1 on failure: hazard_lambda, kappa0, alpha0 or beta0
 *         not positive, max_run_length below 16 or too large to size the
 *         arrays for, or allocation failure
 *
 * @note Runs longer than max_run_length are still followed, the two most
 *       probable of them. See MAX RUN LENGTH at the top of this file. Memory
 *       usage scales linearly with max_run_length.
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
 * When every run length is in use, the last entry stands for all runs of that
 * length or more.
 *
 * @param b        Pointer to detector
 * @param out      Receives P(run length = i) at out[i]
 * @param max_len  Number of entries out can hold. active_len is always enough,
 *                 and active_len never exceeds capacity.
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

/** @brief Get the probability density given to the latest observation. */
static inline double bocpd_ultra_get_predictive(const bocpd_asm_t *b) {
    return b->predictive;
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
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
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

/*=============================================================================
 * PUBLIC API - GRID OF DETECTORS
 *============================================================================*/

/**
 * @brief Initialize a grid of detectors that differ only in beta0.
 *
 * Detector i starts its runs from prior.beta0 × beta0_ratio^(i - (n - 1) / 2),
 * so with an odd n_detectors the middle one uses prior.beta0 itself.
 *
 * @param grid           Pointer to grid struct (caller-allocated)
 * @param n_detectors    Number of values of beta0 to try
 * @param beta0_ratio    Factor between neighbouring values of beta0 (above 1)
 * @param hazard_lambda  Expected run length (shared by all detectors)
 * @param prior          Prior parameters. beta0 is the middle of the grid; the
 *                       other three are shared by all detectors
 * @param max_run_length Run lengths to track one by one (rounded up to a
 *                       multiple of 8)
 *
 * @return 0 on success, -1 on failure: anything bocpd_pool_init() rejects, a
 *         beta0_ratio that is not above 1, or a grid whose ends fall outside
 *         the range of a double
 */
int bocpd_grid_init(bocpd_grid_t *grid, size_t n_detectors, double beta0_ratio,
                    double hazard_lambda, bocpd_prior_t prior,
                    size_t max_run_length);

/**
 * @brief Free the grid and all its detectors.
 *
 * @param grid  Pointer to grid (NULL-safe)
 */
void bocpd_grid_free(bocpd_grid_t *grid);

/**
 * @brief Reset every detector and every score, keeping each detector's beta0.
 *
 * @param grid  Pointer to grid (NULL-safe)
 */
void bocpd_grid_reset(bocpd_grid_t *grid);

/**
 * @brief Give one observation to every detector and update the scores.
 *
 * A NaN or infinity restarts every detector, as it does a single one, and
 * leaves the scores as they were.
 *
 * @param grid  Pointer to grid (NULL-safe)
 * @param x     New observation value
 *
 * @note One grid must not be stepped from two threads at once.
 */
void bocpd_grid_step(bocpd_grid_t *grid, double x);

/**
 * @brief Get the detector that has predicted the stream best so far.
 *
 * Read map_runlength, p_changepoint and the posterior from it as from any
 * detector. Which detector this is can change from one step to the next, and
 * most often does near the start of a stream.
 *
 * @param grid  Pointer to an initialized grid
 */
static inline const bocpd_asm_t *bocpd_grid_best(const bocpd_grid_t *grid) {
    return &grid->pool.detectors[grid->best];
}

#ifdef __cplusplus
}
#endif

#endif /* BOCPD_ASM_H */