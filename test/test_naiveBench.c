/**
 * @file bocpd_comparison_test.c
 * @brief Head-to-head comparison of Naive vs Optimized BOCPD implementations
 * 
 * This test verifies correctness (both implementations compute the same
 * run-length distribution) and measures performance speedup from optimizations.
 * It exits non-zero if the correctness check fails.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#endif

#include "bocpd_asm.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*=============================================================================
 * Timing Utilities
 *=============================================================================*/

static double get_time_ms(void)
{
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
#endif
}

/*=============================================================================
 * Random Number Generator (deterministic for reproducibility)
 *=============================================================================*/

static uint64_t rng_state = 12345;

static void rng_seed(uint64_t seed)
{
    rng_state = seed;
}

static double rand_uniform(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(rng_state >> 11) / (double)(1ULL << 53);
}

static double rand_normal(void)
{
    double u1 = rand_uniform();
    double u2 = rand_uniform();
    if (u1 < 1e-10) u1 = 1e-10;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/*=============================================================================
 * Naive BOCPD Implementation (embedded for self-contained test)
 *
 * Textbook Adams & MacKay: one Student-t density through libm per run length,
 * then the posterior update as a separate step. Run length k means k
 * observations in the current run, as in the library. The capacity and
 * truncation rules are the library's as well, because they decide which
 * distribution is being computed. Nothing else is shared, so the two can be
 * checked against each other.
 *=============================================================================*/

#define NAIVE_TRUNC_THRESH 1e-6 /* the library's default trunc_thresh */

typedef struct {
    double mu0, kappa0, alpha0, beta0;
    double hazard;
    size_t max_len;
    size_t active_len;   /* entries of r */
    size_t n_runs;       /* runs alive: one more than active_len once the last
                            slot holds two */
    size_t t;

    double *r;           /* the distribution: probability of each run length */
    double *weight;      /* probability of each run. It differs from r only in
                            the last slot, whose two runs follow each other here */
    double *r_new;
    double *log_pp;
    double *post_mu;
    double *post_kappa;
    double *post_alpha;
    double *post_beta;

    size_t map_runlength;
    double p_changepoint;
} bocpd_naive_t;

/* One run with everything that is known about it */
typedef struct {
    double weight, mu, kappa, alpha, beta;
} naive_run_t;

static double student_t_logpdf(double x, double mu, double nu, double sigma_sq)
{
    double z = (x - mu);
    double z2 = z * z;
    double t = z2 / (sigma_sq * nu);
    
    double log_pdf = lgamma((nu + 1.0) / 2.0) 
                   - lgamma(nu / 2.0)
                   - 0.5 * log(nu * M_PI * sigma_sq)
                   - ((nu + 1.0) / 2.0) * log(1.0 + t);
    
    return log_pdf;
}

/* Back to the state before any observation: one hypothesis, the prior */
static void bocpd_naive_reset(bocpd_naive_t *b)
{
    b->r[0] = 1.0;
    b->weight[0] = 1.0;
    b->post_mu[0] = b->mu0;
    b->post_kappa[0] = b->kappa0;
    b->post_alpha[0] = b->alpha0;
    b->post_beta[0] = b->beta0;

    b->active_len = 1;
    b->n_runs = 1;
    b->t = 0;
    b->map_runlength = 0;
    b->p_changepoint = 0.0;
}

static int bocpd_naive_init(bocpd_naive_t *b, double hazard_lambda,
                            double mu0, double kappa0, double alpha0, double beta0,
                            size_t max_len)
{
    memset(b, 0, sizeof(*b));

    b->mu0 = mu0;
    b->kappa0 = kappa0;
    b->alpha0 = alpha0;
    b->beta0 = beta0;
    b->hazard = 1.0 / hazard_lambda;
    b->max_len = max_len;

    /* The last slot holds two runs, so there can be max_len + 1 of them, and
     * one more while a step is deciding which two to keep */
    b->r = calloc(max_len, sizeof(double));
    b->weight = calloc(max_len + 1, sizeof(double));
    b->r_new = calloc(max_len + 2, sizeof(double));
    b->log_pp = calloc(max_len + 1, sizeof(double));
    b->post_mu = calloc(max_len + 2, sizeof(double));
    b->post_kappa = calloc(max_len + 2, sizeof(double));
    b->post_alpha = calloc(max_len + 2, sizeof(double));
    b->post_beta = calloc(max_len + 2, sizeof(double));

    if (!b->r || !b->weight || !b->r_new || !b->log_pp || !b->post_mu ||
        !b->post_kappa || !b->post_alpha || !b->post_beta)
    {
        return -1;
    }

    bocpd_naive_reset(b);
    return 0;
}

static void bocpd_naive_free(bocpd_naive_t *b)
{
    free(b->r);
    free(b->weight);
    free(b->r_new);
    free(b->log_pp);
    free(b->post_mu);
    free(b->post_kappa);
    free(b->post_alpha);
    free(b->post_beta);
    memset(b, 0, sizeof(*b));
}

/* Run i as the step has just left it: grown, and holding x */
static naive_run_t naive_get(const bocpd_naive_t *b, size_t i)
{
    naive_run_t run = {b->r_new[i], b->post_mu[i], b->post_kappa[i],
                       b->post_alpha[i], b->post_beta[i]};

    return run;
}

static void naive_put(bocpd_naive_t *b, size_t i, naive_run_t run)
{
    b->r_new[i] = run.weight;
    b->post_mu[i] = run.mu;
    b->post_kappa[i] = run.kappa;
    b->post_alpha[i] = run.alpha;
    b->post_beta[i] = run.beta;
}

/* The more probable first. Runs of equal weight keep their order. */
static void naive_order(naive_run_t *first, naive_run_t *second)
{
    if (second->weight > first->weight)
    {
        naive_run_t held = *first;

        *first = *second;
        *second = held;
    }
}

static void bocpd_naive_step(bocpd_naive_t *b, double x)
{
    const size_t n = b->n_runs;
    const size_t cap = b->max_len;
    double h = b->hazard;
    double omh = 1.0 - h;

    /* Predictive density of x under each run */
    double highest = -HUGE_VAL;
    for (size_t i = 0; i < n; i++)
    {
        double kappa = b->post_kappa[i];
        double mu = b->post_mu[i];
        double alpha = b->post_alpha[i];
        double beta = b->post_beta[i];

        double nu = 2.0 * alpha;
        double sigma_sq = beta * (kappa + 1.0) / (alpha * kappa);

        b->log_pp[i] = student_t_logpdf(x, mu, nu, sigma_sq);
        if (b->log_pp[i] > highest)
            highest = b->log_pp[i];
    }

    /*
     * Every run either grows by one or ends. Densities are taken relative to the
     * largest: the factor cancels on normalizing, and an outlier can no longer
     * underflow every one of them to zero.
     */
    double r0_sum = 0.0;
    for (size_t i = 0; i < n; i++)
    {
        double r_pp = b->weight[i] * exp(b->log_pp[i] - highest);

        b->r_new[i + 1] = r_pp * omh;
        r0_sum += r_pp * h;
    }
    b->r_new[0] = r0_sum;

    /* Run i is run i - 1 having absorbed x. Run 0 is the prior: x was scored
     * under the runs it ended, so the new run starts empty. */
    for (size_t i = n; i > 0; i--)
    {
        double kappa_old = b->post_kappa[i - 1];
        double mu_old = b->post_mu[i - 1];
        double alpha_old = b->post_alpha[i - 1];
        double beta_old = b->post_beta[i - 1];

        double kappa_new = kappa_old + 1.0;
        double mu_new = (kappa_old * mu_old + x) / kappa_new;
        double alpha_new = alpha_old + 0.5;
        double beta_new = beta_old + 0.5 * (x - mu_old) * (x - mu_new);

        b->post_kappa[i] = kappa_new;
        b->post_mu[i] = mu_new;
        b->post_alpha[i] = alpha_new;
        b->post_beta[i] = beta_new;
    }

    b->post_mu[0] = b->mu0;
    b->post_kappa[0] = b->kappa0;
    b->post_alpha[0] = b->alpha0;
    b->post_beta[0] = b->beta0;

    /*
     * Every run of max_len - 1 observations or more shares the last slot, and
     * two of them are kept, as runs max_len - 1 and max_len. The run that has
     * just reached max_len - 1 observations is at that index. With it are the
     * two kept so far, now one place up, or, the first time, the one run at
     * max_len. The two most probable stay and a third is merged into the first.
     * They are taken in the library's order, which matters only on a tie.
     */
    size_t len = n + 1;
    int pair = 0;

    if (len > cap)
    {
        naive_run_t among[3];
        size_t n_among = 0;

        for (size_t i = cap; i < len; i++)
            among[n_among++] = naive_get(b, i);
        among[n_among++] = naive_get(b, cap - 1);

        naive_order(&among[0], &among[1]);
        if (n_among == 3)
        {
            naive_order(&among[1], &among[2]);
            naive_order(&among[0], &among[1]);
            among[0].weight += among[2].weight;
        }

        naive_put(b, cap - 1, among[0]);
        naive_put(b, cap, among[1]);
        len = cap + 1;
        pair = 1;
    }

    /* The distribution over run lengths: the pair shows as one entry */
    size_t n_shown = pair ? cap : len;

    for (size_t i = 0; i < n_shown; i++)
        b->r[i] = b->r_new[i];
    if (pair)
        b->r[cap - 1] += b->r_new[cap];

    /* Negligible trailing run lengths are dropped */
    double sum = 0.0;
    for (size_t i = 0; i < n_shown; i++)
        sum += b->r[i];

    while (n_shown > 1 && b->r[n_shown - 1] < NAIVE_TRUNC_THRESH * sum)
        n_shown--;

    /* The pair goes when the last slot does */
    if (n_shown < cap)
        pair = 0;

    sum = 0.0;
    for (size_t i = 0; i < n_shown; i++)
        sum += b->r[i];

    for (size_t i = 0; i < n_shown; i++)
        b->r[i] /= sum;

    b->active_len = n_shown;
    b->n_runs = pair ? cap + 1 : n_shown;

    for (size_t i = 0; i < b->n_runs; i++)
        b->weight[i] = b->r_new[i] / sum;

    size_t max_idx = 0;
    for (size_t i = 1; i < n_shown; i++)
    {
        if (b->r[i] > b->r[max_idx])
            max_idx = i;
    }

    b->t++;

    /* kappa has grown by one for each observation in a run. That count is the
     * run's index, except in the last slot, where it is the count of the more
     * probable of the two runs. */
    b->map_runlength = (size_t)(b->post_kappa[max_idx] - b->kappa0 + 0.5);

    double p = 0.0;
    size_t lim = (b->active_len < 5) ? b->active_len : 5;
    for (size_t i = 0; i < lim; i++)
        p += b->r[i];
    b->p_changepoint = p;
}

/*=============================================================================
 * Test Functions
 *=============================================================================*/

static void print_separator(void)
{
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
}

/* Returns 1 on pass, 0 on failure */
static int test_correctness(void)
{
    printf("\n");
    print_separator();
    printf("  TEST 1: CORRECTNESS VERIFICATION\n");
    printf("  Verify both implementations compute the same run-length distribution\n");
    print_separator();
    printf("\n");
    
    /* Long enough for the run after the changepoint to outgrow the capacity, so
     * the comparison also covers a run being followed past it. */
    const int N = 600;
    const int CHANGE_POINT = 100;
    const double MAX_P_DIFF = 1e-6;
    const double MAX_L1 = 1e-4;
    
    double *data = malloc(N * sizeof(double));
    rng_seed(42);
    for (int i = 0; i < N; i++)
    {
        if (i < CHANGE_POINT)
            data[i] = rand_normal();
        else
            data[i] = rand_normal() + 5.0;
    }
    
    bocpd_asm_t optimized;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_ultra_init(&optimized, 100.0, prior, 256);
    
    /* The library rounds its capacity up, so the naive takes its own from it */
    bocpd_naive_t naive;
    bocpd_naive_init(&naive, 100.0, 0.0, 1.0, 1.0, 1.0, optimized.capacity);

    double *posterior = malloc(optimized.capacity * sizeof(double));

    int naive_detect = -1;
    int opt_detect = -1;
    double worst_p_diff = 0.0;
    double worst_l1 = 0.0;
    int map_mismatches = 0;
    size_t longest_run = 0;

    printf("  Running both implementations on same data...\n\n");
    printf("  %5s  %8s  %8s  %8s  %8s\n", "t", "Naive_RL", "Opt_RL", "Naive_P", "Opt_P");
    printf("  %5s  %8s  %8s  %8s  %8s\n", "-----", "--------", "--------", "--------", "--------");
    
    for (int t = 0; t < N; t++)
    {
        bocpd_naive_step(&naive, data[t]);
        bocpd_ultra_step(&optimized, data[t]);

        size_t n_opt = bocpd_ultra_get_posterior(&optimized, posterior, optimized.capacity);
        size_t longest = (n_opt > naive.active_len) ? n_opt : naive.active_len;
        double l1 = 0.0;
        for (size_t i = 0; i < longest; i++)
        {
            double p_opt = (i < n_opt) ? posterior[i] : 0.0;
            double p_naive = (i < naive.active_len) ? naive.r[i] : 0.0;
            l1 += fabs(p_opt - p_naive);
        }
        if (l1 > worst_l1)
            worst_l1 = l1;

        double p_diff = fabs(naive.p_changepoint - optimized.p_changepoint);
        if (p_diff > worst_p_diff)
            worst_p_diff = p_diff;

        /* The MAP can legitimately differ on a near tie, so compare what it points
         * at. A run that has outgrown the capacity is reported by its length, and
         * its probability is in the last slot. */
        size_t opt_slot = (optimized.map_runlength < n_opt)
                              ? optimized.map_runlength : n_opt - 1;
        size_t naive_slot = (naive.map_runlength < naive.active_len)
                                ? naive.map_runlength : naive.active_len - 1;
        double at_opt_map = (opt_slot < naive.active_len) ? naive.r[opt_slot] : 0.0;

        if (at_opt_map < naive.r[naive_slot] - 1e-5 ||
            (opt_slot == naive_slot && optimized.map_runlength != naive.map_runlength))
            map_mismatches++;

        if (optimized.map_runlength > longest_run)
            longest_run = optimized.map_runlength;

        if (t >= CHANGE_POINT - 3 && t <= CHANGE_POINT + 5)
        {
            printf("  %5d  %8zu  %8zu  %8.4f  %8.4f", 
                   t, naive.map_runlength, optimized.map_runlength,
                   naive.p_changepoint, optimized.p_changepoint);
            
            if (t == CHANGE_POINT)
                printf("  <-- TRUE CHANGEPOINT");
            
            printf("\n");
        }
        
        if (naive_detect < 0 && t > 10 && naive.map_runlength < 3 && naive.p_changepoint > 0.5)
            naive_detect = t;
        if (opt_detect < 0 && t > 10 && optimized.map_runlength < 3 && optimized.p_changepoint > 0.5)
            opt_detect = t;
    }
    
    printf("\n");
    printf("  Naive detected changepoint at:     t = %d\n", naive_detect);
    printf("  Optimized detected changepoint at: t = %d\n", opt_detect);
    printf("  True changepoint at:               t = %d\n", CHANGE_POINT);
    printf("\n");
    printf("  Agreement over all %d steps:\n", N);
    printf("  Largest difference in P(changepoint):  %.2e  (limit %.0e)\n", worst_p_diff, MAX_P_DIFF);
    printf("  Largest L1 distance of distributions:  %.2e  (limit %.0e)\n", worst_l1, MAX_L1);
    printf("  Steps with a different MAP run length: %d\n", map_mismatches);
    printf("  Longest run reported:                  %zu  (capacity %zu)\n",
           longest_run, optimized.capacity);

    int naive_ok = (naive_detect >= CHANGE_POINT - 5 && naive_detect <= CHANGE_POINT + 5);
    int opt_ok = (opt_detect >= CHANGE_POINT - 10 && opt_detect <= CHANGE_POINT + 10);
    int agree_ok = (worst_p_diff <= MAX_P_DIFF && worst_l1 <= MAX_L1 && map_mismatches == 0);
    int outgrown_ok = (longest_run > optimized.capacity);
    int pass = naive_ok && opt_ok && agree_ok && outgrown_ok;
    
    printf("\n  Result: %s\n", pass ? "PASS - Both implementations agree and detect the changepoint"
                                   : "FAIL - Implementations disagree or detection is outside the expected range");
    
    bocpd_naive_free(&naive);
    bocpd_ultra_free(&optimized);
    free(posterior);
    free(data);

    return pass;
}

static void test_single_detector_throughput(void)
{
    printf("\n");
    print_separator();
    printf("  TEST 2: SINGLE DETECTOR THROUGHPUT\n");
    printf("  Measure observations/second for a single detector\n");
    print_separator();
    printf("\n");
    
    const int N_SAMPLES = 380;
    const int N_WARMUP = 100;
    const int N_RUNS = 5;
    
    double *data = malloc(N_SAMPLES * sizeof(double));
    rng_seed(12345);
    for (int i = 0; i < N_SAMPLES; i++)
        data[i] = rand_normal();
    
    /* Naive Implementation */
    bocpd_naive_t naive;
    bocpd_naive_init(&naive, 100.0, 0.0, 1.0, 1.0, 1.0, 256);
    
    for (int i = 0; i < N_WARMUP; i++)
        bocpd_naive_step(&naive, data[i % N_SAMPLES]);
    
    double naive_best = 1e9;
    for (int run = 0; run < N_RUNS; run++)
    {
        bocpd_naive_reset(&naive);
        
        double t0 = get_time_ms();
        for (int i = 0; i < N_SAMPLES; i++)
            bocpd_naive_step(&naive, data[i]);
        double t1 = get_time_ms();
        
        if (t1 - t0 < naive_best)
            naive_best = t1 - t0;
    }
    
    double naive_throughput = N_SAMPLES / (naive_best / 1000.0);
    double naive_latency = naive_best * 1000.0 / N_SAMPLES;
    
    bocpd_naive_free(&naive);
    
    /* Optimized Implementation */
    bocpd_asm_t optimized;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_ultra_init(&optimized, 100.0, prior, 256);
    
    for (int i = 0; i < N_WARMUP; i++)
        bocpd_ultra_step(&optimized, data[i % N_SAMPLES]);
    
    double opt_best = 1e9;
    for (int run = 0; run < N_RUNS; run++)
    {
        bocpd_ultra_reset(&optimized);
        
        double t0 = get_time_ms();
        for (int i = 0; i < N_SAMPLES; i++)
            bocpd_ultra_step(&optimized, data[i]);
        double t1 = get_time_ms();
        
        if (t1 - t0 < opt_best)
            opt_best = t1 - t0;
    }
    
    double opt_throughput = N_SAMPLES / (opt_best / 1000.0);
    double opt_latency = opt_best * 1000.0 / N_SAMPLES;
    
    bocpd_ultra_free(&optimized);
    free(data);
    
    double speedup = naive_best / opt_best;
    
    printf("  %-25s %15s %15s %10s\n", "", "Naive", "Optimized", "Speedup");
    printf("  %-25s %15s %15s %10s\n", "-------------------------", "---------------", "---------------", "----------");
    printf("  %-25s %12.0f /s %12.0f /s %9.1fx\n", "Throughput", naive_throughput, opt_throughput, speedup);
    printf("  %-25s %12.2f us %12.2f us %9.1fx\n", "Latency per observation", naive_latency, opt_latency, speedup);
    printf("  %-25s %12.2f ms %12.2f ms %9.1fx\n", "Time for 500 samples", naive_best, opt_best, speedup);
    printf("\n");
}

static void test_multi_detector_throughput(void)
{
    printf("\n");
    print_separator();
    printf("  TEST 3: MULTI-DETECTOR THROUGHPUT (100 instruments)\n");
    printf("  Simulate processing 100 financial instruments\n");
    print_separator();
    printf("\n");
    
    const int N_DETECTORS = 100;
    const int N_STEPS = 100;
    const int N_RUNS = 5;
    
    double **data = malloc(N_DETECTORS * sizeof(double*));
    rng_seed(54321);
    for (int i = 0; i < N_DETECTORS; i++)
    {
        data[i] = malloc(N_STEPS * sizeof(double));
        for (int j = 0; j < N_STEPS; j++)
            data[i][j] = rand_normal();
    }
    
    /* Naive Implementation */
    bocpd_naive_t *naive_detectors = malloc(N_DETECTORS * sizeof(bocpd_naive_t));
    
    double naive_alloc_time = get_time_ms();
    for (int i = 0; i < N_DETECTORS; i++)
        bocpd_naive_init(&naive_detectors[i], 100.0, 0.0, 1.0, 1.0, 1.0, 256);
    naive_alloc_time = get_time_ms() - naive_alloc_time;
    
    double naive_best = 1e9;
    for (int run = 0; run < N_RUNS; run++)
    {
        for (int i = 0; i < N_DETECTORS; i++)
            bocpd_naive_reset(&naive_detectors[i]);
        
        double t0 = get_time_ms();
        for (int t = 0; t < N_STEPS; t++)
        {
            for (int i = 0; i < N_DETECTORS; i++)
                bocpd_naive_step(&naive_detectors[i], data[i][t]);
        }
        double t1 = get_time_ms();
        
        if (t1 - t0 < naive_best)
            naive_best = t1 - t0;
    }
    
    for (int i = 0; i < N_DETECTORS; i++)
        bocpd_naive_free(&naive_detectors[i]);
    free(naive_detectors);
    
    int total_obs = N_DETECTORS * N_STEPS;
    double naive_throughput = total_obs / (naive_best / 1000.0);
    
    /* Optimized Implementation (Pool) */
    bocpd_pool_t pool;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    
    double pool_alloc_time = get_time_ms();
    bocpd_pool_init(&pool, N_DETECTORS, 100.0, prior, 256);
    pool_alloc_time = get_time_ms() - pool_alloc_time;
    
    double pool_best = 1e9;
    for (int run = 0; run < N_RUNS; run++)
    {
        bocpd_pool_reset(&pool);
        
        double t0 = get_time_ms();
        for (int t = 0; t < N_STEPS; t++)
        {
            for (int i = 0; i < N_DETECTORS; i++)
                bocpd_ultra_step(&pool.detectors[i], data[i][t]);
        }
        double t1 = get_time_ms();
        
        if (t1 - t0 < pool_best)
            pool_best = t1 - t0;
    }
    
    bocpd_pool_free(&pool);
    
    double pool_throughput = total_obs / (pool_best / 1000.0);
    
    for (int i = 0; i < N_DETECTORS; i++)
        free(data[i]);
    free(data);
    
    printf("  Configuration: %d detectors x %d steps = %d total observations\n\n", 
           N_DETECTORS, N_STEPS, total_obs);
    
    printf("  ALLOCATION TIME:\n");
    printf("  %-30s %10.2f ms\n", "Naive (100 x malloc)", naive_alloc_time);
    printf("  %-30s %10.2f ms  (%.1fx faster)\n", "Pool (1 x malloc)", pool_alloc_time, naive_alloc_time / pool_alloc_time);
    printf("\n");
    
    printf("  PROCESSING THROUGHPUT:\n");
    printf("  %-30s %10.0f obs/sec\n", "Naive", naive_throughput);
    printf("  %-30s %10.0f obs/sec  (%.1fx vs naive)\n", "Optimized (pool)", pool_throughput, pool_throughput / naive_throughput);
    printf("\n");
    
    printf("  PROCESSING TIME:\n");
    printf("  %-30s %10.2f ms\n", "Naive", naive_best);
    printf("  %-30s %10.2f ms\n", "Optimized (pool)", pool_best);
    printf("\n");
}

static void test_large_scale(void)
{
    printf("\n");
    print_separator();
    printf("  TEST 4: LARGE SCALE BENCHMARK (380 instruments x 500 steps)\n");
    printf("  Realistic trading system simulation\n");
    print_separator();
    printf("\n");
    
    const int N_DETECTORS = 380;
    const int N_STEPS = 500;
    const int N_AFTER = 15;
    
    double **data = malloc(N_DETECTORS * sizeof(double*));
    int *change_at = malloc(N_DETECTORS * sizeof(int));
    rng_seed(99999);
    
    int n_with_change = N_DETECTORS / 10;
    
    for (int i = 0; i < N_DETECTORS; i++)
    {
        data[i] = malloc(N_STEPS * sizeof(double));
        change_at[i] = (i < n_with_change) ? (100 + (i * 7) % 300) : -1;
        
        for (int j = 0; j < N_STEPS; j++)
        {
            double mean = (change_at[i] > 0 && j >= change_at[i]) ? 3.0 : 0.0;
            data[i][j] = rand_normal() + mean;
        }
    }
    
    bocpd_pool_t pool;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    
    double alloc_time = get_time_ms();
    bocpd_pool_init(&pool, N_DETECTORS, 100.0, prior, 256);
    alloc_time = get_time_ms() - alloc_time;
    
    double t0 = get_time_ms();
    
    for (int t = 0; t < N_STEPS; t++)
    {
        for (int i = 0; i < N_DETECTORS; i++)
        {
            bocpd_ultra_step(&pool.detectors[i], data[i][t]);
        }
    }
    
    double t1 = get_time_ms();
    double processing_time = t1 - t0;
    
    int total_obs = N_DETECTORS * N_STEPS;
    double throughput = total_obs / (processing_time / 1000.0);
    double per_step = processing_time / N_STEPS;
    
    /*
     * Whether each shift was found, replayed outside the timed region and judged
     * as test_bocpd_fast.c does: N_AFTER observations into the new run, the MAP
     * run length should be about N_AFTER.
     */
    int changepoints_detected = 0;

    for (int i = 0; i < n_with_change; i++)
    {
        bocpd_asm_t *det = &pool.detectors[i];

        bocpd_ultra_reset(det);
        for (int t = 0; t < change_at[i] + N_AFTER; t++)
            bocpd_ultra_step(det, data[i][t]);

        long error = (long)det->map_runlength - N_AFTER;
        if (error >= -3 && error <= 3)
            changepoints_detected++;
    }

    bocpd_pool_free(&pool);
    
    for (int i = 0; i < N_DETECTORS; i++)
        free(data[i]);
    free(data);
    free(change_at);
    
    printf("  Configuration:\n");
    printf("    Instruments:          %d\n", N_DETECTORS);
    printf("    Time steps:           %d\n", N_STEPS);
    printf("    Total observations:   %d\n", total_obs);
    printf("    Instruments w/ shift: %d\n", n_with_change);
    printf("\n");
    
    printf("  Performance:\n");
    printf("    Allocation time:      %.2f ms\n", alloc_time);
    printf("    Processing time:      %.2f ms\n", processing_time);
    printf("    Throughput:           %.0f obs/sec\n", throughput);
    printf("    Per time step:        %.2f ms (all %d instruments)\n", per_step, N_DETECTORS);
    printf("    Per instrument/step:  %.2f us\n", per_step * 1000.0 / N_DETECTORS);
    printf("    Changepoints found:   %d / %d expected\n", changepoints_detected, n_with_change);
    printf("\n");
}

static void print_summary(void)
{
    printf("\n");
    printf("================================================================================\n");
    printf("                                 SUMMARY\n");
    printf("================================================================================\n");
    printf("\n");
    printf("  OPTIMIZATIONS IMPLEMENTED:\n");
    printf("\n");
    printf("  [V4] Single-Pass Core\n");
    printf("      - Prediction and posterior update fused into one loop\n");
    printf("      - One log and one exp per run length, no lgamma per step\n");
    printf("      - Hypotheses stay in place; the head moves, not the data\n");
    printf("\n");
    printf("  [General] Pool Allocator\n");
    printf("      - Single malloc for all detectors\n");
    printf("      - One shared copy of the per-count tables\n");
    printf("\n");
}

/*=============================================================================
 * Main
 *=============================================================================*/

int main(void)
{
    printf("\n");
    printf("================================================================================\n");
    printf("          BOCPD PERFORMANCE COMPARISON: NAIVE vs OPTIMIZED V3.1\n");
    printf("================================================================================\n");
    
    int correct = test_correctness();
    test_single_detector_throughput();
    test_multi_detector_throughput();
    test_large_scale();
    print_summary();
    
    if (!correct)
    {
        printf("  FAILED: the correctness verification did not pass.\n\n");
        return 1;
    }

    printf("  All tests completed.\n\n");
    
    return 0;
}