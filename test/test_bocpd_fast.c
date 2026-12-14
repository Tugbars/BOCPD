/**
 * @file test_bocpd_fast.c
 * @brief Test and benchmark optimized BOCPD (AVX2 version)
 *
 * Build via CMake from root:
 *   cmake -B build -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build
 *   ./build/test_bocpd_fast
 */

/* clock_gettime() is POSIX, not ISO C, and the build asks for strict C11 */
#define _POSIX_C_SOURCE 199309L

#include "bocpd_asm.h"

/* The header must not define names that belong to the program including it.
 * It once defined both of these, and a program with a helper called
 * aligned_free had it silently turned into a redefinition of free(). */
#if defined(aligned_alloc) || defined(aligned_free)
#error "bocpd_asm.h defines an allocation macro"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#ifdef _MSC_VER
#include <malloc.h>
#define STACK_SHIFT(n) _alloca(n)
#else
#define STACK_SHIFT(n) __builtin_alloca(n)
#endif

#ifdef _WIN32
#include <windows.h>
static double get_time_ms(void)
{
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
static double get_time_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#endif

/* Simple random normal using Box-Muller */
static int randn_have_spare = 0;
static double randn_spare = 0.0;

static void randn_reset(void)
{
    randn_have_spare = 0;
    randn_spare = 0.0;
}

static double randn(double mu, double sigma)
{
    if (randn_have_spare)
    {
        randn_have_spare = 0;
        return randn_spare * sigma + mu;
    }

    double u, v, s;
    do
    {
        u = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        v = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    s = sqrt(-2.0 * log(s) / s);
    randn_spare = v * s;
    randn_have_spare = 1;
    return u * s * sigma + mu;
}

static int test_mean_shift(void)
{
    printf("=== Test: Mean Shift Detection (AVX2) ===\n");

    bocpd_asm_t cpd;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    if (bocpd_ultra_init(&cpd, 250.0, prior, 1000) != 0)
    {
        printf("FAIL: Could not initialize BOCPD\n");
        return -1;
    }

    srand(12345);

    const int n1 = 100;
    const int n2 = 100;
    const int n_total = n1 + n2;

    int change_detected = 0;
    int detection_time = -1;
    size_t prev_map_rl = 0;

    printf("Data: N(0,1) for %d samples, then N(5,1) for %d samples\n", n1, n2);
    printf("True change point at t=%d\n\n", n1);

    for (int t = 0; t < n_total; t++)
    {
        double x = (t < n1) ? randn(0.0, 1.0) : randn(5.0, 1.0);

        bocpd_ultra_step(&cpd, x);
        size_t map_rl = bocpd_ultra_get_map(&cpd);
        double p_change = bocpd_ultra_get_change_prob(&cpd);

        if (t >= n1 - 5 && t <= n1 + 10)
        {
            printf("t=%3d: x=%7.3f  MAP_rl=%3zu  P(rl<5)=%.4f %s\n",
                   t, x, map_rl, p_change,
                   (map_rl < 5 && prev_map_rl > 10) ? " <-- CHANGE" : "");
        }

        if (!change_detected && t >= n1 && map_rl < 5 && prev_map_rl > 10)
        {
            change_detected = 1;
            detection_time = t;
        }

        prev_map_rl = map_rl;
    }

    printf("\n");
    if (change_detected)
    {
        printf("PASS: Change detected at t=%d (true: %d, delay: %d)\n",
               detection_time, n1, detection_time - n1);
    }
    else
    {
        printf("FAIL: Change not detected\n");
    }

    bocpd_ultra_free(&cpd);
    return change_detected ? 0 : -1;
}

/*
 * 15 observations after a shift, the MAP run length should be about 15. A
 * density that blows up on outliers fails this: the detector still flags the
 * shift, but it keeps collapsing to short runs and never reports the real age.
 */
static int test_run_length_after_shift(void)
{
    printf("=== Test: Run Length After Shift ===\n");

    const int n_seeds = 50;
    const int n_before = 500;
    const int n_after = 15;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    int correct = 0;

    for (int seed = 0; seed < n_seeds; seed++)
    {
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 250.0, prior, 1024) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        srand(1000 + seed);
        randn_reset();

        for (int t = 0; t <= n_before + n_after; t++)
            bocpd_ultra_step(&cpd, randn(t < n_before ? 0.0 : 5.0, 1.0));

        long error = (long)bocpd_ultra_get_map(&cpd) - n_after;
        if (error >= -3 && error <= 3)
            correct++;

        bocpd_ultra_free(&cpd);
    }

    printf("MAP within 3 of the true age in %d/%d runs\n", correct, n_seeds);

    if (correct < n_seeds * 9 / 10)
    {
        printf("FAIL: run length does not track the changepoint\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * With no changepoints, false alarms should be rare and long runs should
 * survive. Both limits are far from where a correct detector lands: exact BOCPD
 * gives about 2 alarms here and keeps nearly all 1024 run lengths.
 */
static int test_stationary_data(void)
{
    printf("=== Test: Stationary Data ===\n");

    const int n_obs = 20000;
    const int n_warmup = 500;
    const int max_alarms = 20;
    const double min_active = 500.0;
    bocpd_asm_t cpd;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    if (bocpd_ultra_init(&cpd, 250.0, prior, 1024) != 0)
    {
        printf("FAIL: Could not initialize BOCPD\n\n");
        return -1;
    }

    srand(2024);
    randn_reset();

    int alarms = 0;
    int was_high = 0;
    double active_sum = 0.0;

    for (int t = 0; t < n_obs; t++)
    {
        bocpd_ultra_step(&cpd, randn(0.0, 1.0));

        if (t < n_warmup)
            continue;

        int is_high = bocpd_ultra_get_change_prob(&cpd) > 0.5;
        alarms += is_high && !was_high;
        was_high = is_high;
        active_sum += (double)cpd.active_len;
    }

    double mean_active = active_sum / (n_obs - n_warmup);
    bocpd_ultra_free(&cpd);

    printf("False alarms: %d, mean active run lengths: %.1f\n", alarms, mean_active);

    if (alarms > max_alarms || mean_active < min_active)
    {
        printf("FAIL: detector keeps resetting on stationary data\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * A run that outlasts the capacity is still one run. The detector once dropped
 * it at the capacity. Only runs that had started later were left, the most
 * likely of them kept changing, and on data that never changed the reported run
 * length fell again and again.
 *
 * Followed past the capacity, the run from the first observation is reported at
 * its full length, the change after it is still found, and the run that the
 * change starts is counted past the capacity in its turn.
 */
static int test_run_longer_than_capacity(void)
{
    printf("=== Test: Run Longer Than The Capacity ===\n");

    enum { MAX_RUN = 64, N_SEEDS = 20, N_BEFORE = 2000, N_AFTER = 400, N_SETTLED = 200 };
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    long steps = 0;
    long whole_run = 0;
    int counted_on = 0;

    for (int seed = 0; seed < N_SEEDS; seed++)
    {
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 250.0, prior, MAX_RUN) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        srand(3000 + seed);
        randn_reset();

        for (int t = 0; t < N_BEFORE; t++)
        {
            bocpd_ultra_step(&cpd, randn(0.0, 1.0));

            if (t >= N_SETTLED)
            {
                steps++;
                whole_run += cpd.map_runlength + 3 >= cpd.t;
            }
        }

        for (int t = 0; t < N_AFTER; t++)
            bocpd_ultra_step(&cpd, randn(4.0, 1.0));

        long error = (long)cpd.map_runlength - N_AFTER;
        counted_on += error >= -3 && error <= 3;

        bocpd_ultra_free(&cpd);
    }

    double share = 100.0 * (double)whole_run / (double)steps;

    printf("Before the change, %.1f%% of steps reported the whole run\n", share);
    printf("After it, %d/%d runs were counted to within 3 of their %d observations\n",
           counted_on, N_SEEDS, N_AFTER);

    if (share < 90.0 || counted_on < N_SEEDS * 9 / 10)
    {
        printf("FAIL: a run was not followed past the capacity\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * A change too faint to show within the capacity has to be found all the same.
 * A shift of half a standard deviation takes about 80 observations to tell from
 * noise, and the capacity here is 32.
 *
 * With one run kept in the last slot, every newer run that reached the slot was
 * merged into the old one before it had the evidence to outweigh it, and only
 * about one series in seven ended on the right run. The slot keeps the strongest
 * newer run as well, which goes on gathering evidence there, and about three
 * series in four end with the run that the change started, counted to within 20
 * observations.
 */
static int test_faint_change_at_small_capacity(void)
{
    printf("=== Test: Faint Change At A Small Capacity ===\n");

    enum { MAX_RUN = 32, N_SEEDS = 100, N_BEFORE = 1000, N_AFTER = 300, WITHIN = 20 };
    const double shift = 0.5;
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    int found = 0;

    for (int seed = 0; seed < N_SEEDS; seed++)
    {
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 250.0, prior, MAX_RUN) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        srand(5000 + seed);
        randn_reset();

        for (int t = 0; t < N_BEFORE + N_AFTER; t++)
            bocpd_ultra_step(&cpd, randn(t < N_BEFORE ? 0.0 : shift, 1.0));

        long error = (long)cpd.map_runlength - N_AFTER;
        found += error >= -WITHIN && error <= WITHIN;

        bocpd_ultra_free(&cpd);
    }

    printf("The run after the change was being counted in %d/%d series\n", found, N_SEEDS);

    if (found < N_SEEDS / 2)
    {
        printf("FAIL: a faint change is lost at a small capacity\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * Exact reference: the textbook Student-t through libm. It shares nothing with
 * the library's single-pass identity, tables or fast log and exp, so an error in
 * any of those cannot cancel out. It does share the truncation and capacity
 * rules, because those decide which distribution is being computed.
 *
 * Every run carries its own kappa and alpha here, so the two runs the library
 * keeps apart in its last slot need no arithmetic of their own. They are the
 * last two entries of `run`, scored and updated like any other.
 */
#define REF_CAPACITY 256

typedef struct
{
    double weight;  /* probability of the run */
    double mu, kappa, alpha, beta;
    size_t count;   /* observations in the run */
} ref_run_t;

typedef struct
{
    size_t n;       /* entries of r in use */
    size_t capacity;
    double hazard;
    bocpd_prior_t prior;
    size_t n_runs;  /* runs alive: one more than n once the last slot holds two */
    ref_run_t run[REF_CAPACITY + 1];
    double r[REF_CAPACITY + 1];      /* the distribution as the library reports it */
    size_t count[REF_CAPACITY + 1];  /* the run length each entry is reported as */
    double p_changepoint;
    double ln_predictive;
} reference_t;

/* A run with no observations: the prior */
static ref_run_t reference_new_run(const reference_t *ref, double weight)
{
    ref_run_t run = {weight, ref->prior.mu0, ref->prior.kappa0, ref->prior.alpha0,
                     ref->prior.beta0, 0};

    return run;
}

static void reference_init(reference_t *ref, double lambda, bocpd_prior_t prior,
                           size_t capacity)
{
    memset(ref, 0, sizeof(*ref));
    ref->capacity = capacity;
    ref->hazard = 1.0 / lambda;
    ref->prior = prior;
    ref->n = 1;
    ref->n_runs = 1;
    ref->run[0] = reference_new_run(ref, 1.0);
    ref->r[0] = 1.0;
}

/* The more probable first. Runs of equal weight keep their order. */
static void reference_order(ref_run_t *first, ref_run_t *second)
{
    if (second->weight > first->weight)
    {
        ref_run_t held = *first;

        *first = *second;
        *second = held;
    }
}

static void reference_step(reference_t *ref, double x)
{
    static ref_run_t next[REF_CAPACITY + 2];
    static double ln_p[REF_CAPACITY + 1];
    static double shown[REF_CAPACITY + 1];
    const double pi = 3.14159265358979323846;
    const size_t cap = ref->capacity;
    const size_t n = ref->n_runs;
    double highest = -HUGE_VAL;

    for (size_t i = 0; i < n; i++)
    {
        const ref_run_t *run = &ref->run[i];
        double nu = 2.0 * run->alpha;
        double scale = run->beta * (run->kappa + 1.0) / (run->alpha * run->kappa);
        double z = x - run->mu;

        ln_p[i] = lgamma(run->alpha + 0.5) - lgamma(run->alpha) -
                  0.5 * log(nu * pi * scale) -
                  (run->alpha + 0.5) * log1p(z * z / (nu * scale));
        if (ln_p[i] > highest)
            highest = ln_p[i];
    }

    /* Every run either ends, or absorbs x and is one observation longer */
    double changepoint = 0.0;
    for (size_t i = 0; i < n; i++)
    {
        const ref_run_t *run = &ref->run[i];
        double joint = run->weight * exp(ln_p[i] - highest);
        double mu_new = (run->kappa * run->mu + x) / (run->kappa + 1.0);

        next[i + 1].weight = joint * (1.0 - ref->hazard);
        next[i + 1].beta = run->beta + 0.5 * (x - run->mu) * (x - mu_new);
        next[i + 1].mu = mu_new;
        next[i + 1].kappa = run->kappa + 1.0;
        next[i + 1].alpha = run->alpha + 0.5;
        next[i + 1].count = run->count + 1;
        changepoint += joint * ref->hazard;
    }
    next[0] = reference_new_run(ref, changepoint);

    /* Every run paid the hazard into the changepoint term, so dividing it back
     * out leaves the density of x under all of them together */
    ref->ln_predictive = highest + log(changepoint / ref->hazard);

    /*
     * Every run of capacity - 1 observations or more shares the last slot, and
     * two of them are kept, as entries cap - 1 and cap. The run that has just
     * reached cap - 1 observations is at index cap - 1. With it are the two kept
     * so far, now at cap and cap + 1, or, the first time, the one run at cap.
     * The two most probable stay and a third is merged into the first. They are
     * taken in the library's order, which matters only on a tie.
     */
    size_t len = n + 1;
    int pair = 0;

    if (len > cap)
    {
        ref_run_t among[3];
        size_t n_among = 0;

        for (size_t i = cap; i < len; i++)
            among[n_among++] = next[i];
        among[n_among++] = next[cap - 1];

        reference_order(&among[0], &among[1]);
        if (n_among == 3)
        {
            reference_order(&among[1], &among[2]);
            reference_order(&among[0], &among[1]);
            among[0].weight += among[2].weight;
        }

        next[cap - 1] = among[0];
        next[cap] = among[1];
        len = cap + 1;
        pair = 1;
    }

    /* The distribution as it is reported: the pair shows as one entry, with the
     * length of its more probable run */
    size_t n_shown = pair ? cap : len;
    double sum = 0.0;

    for (size_t i = 0; i < n_shown; i++)
    {
        shown[i] = next[i].weight;
        ref->count[i] = next[i].count;
    }
    if (pair)
        shown[cap - 1] += next[cap].weight;

    for (size_t i = 0; i < n_shown; i++)
        sum += shown[i];

    while (n_shown > 1 && shown[n_shown - 1] / sum < 1e-6)
        n_shown--;

    /* The pair goes when the last slot does */
    if (n_shown < cap)
        pair = 0;

    sum = 0.0;
    for (size_t i = 0; i < n_shown; i++)
        sum += shown[i];

    ref->n = n_shown;
    ref->n_runs = pair ? cap + 1 : n_shown;
    ref->p_changepoint = 0.0;

    for (size_t i = 0; i < n_shown; i++)
    {
        ref->r[i] = shown[i] / sum;
        if (i < 5)
            ref->p_changepoint += ref->r[i];
    }

    for (size_t i = 0; i < ref->n_runs; i++)
    {
        ref->run[i] = next[i];
        ref->run[i].weight /= sum;
    }
}

typedef struct
{
    const char *name;
    size_t max_run;
    double lambda;
    double data_scale;
    int shift_every;
    double shift;
    int outlier_every;
    bocpd_prior_t prior;
    int outgrows;  /* a run must get reported as longer than the capacity */
} reference_case_t;

/*
 * Returns the largest L1 distance from the reference, or -1 on a hard failure.
 * worst_density receives the largest error in the log of `predictive`, and
 * longest_run is raised to the longest run length the library reported.
 */
static double compare_with_reference(const reference_case_t *c, unsigned seed,
                                     double *worst_density, size_t *longest_run)
{
    static reference_t ref;
    static double posterior[REF_CAPACITY + 1];
    bocpd_asm_t cpd;

    if (bocpd_ultra_init(&cpd, c->lambda, c->prior, c->max_run) != 0)
        return -1.0;

    reference_init(&ref, c->lambda, c->prior, cpd.capacity);
    srand(seed);
    randn_reset();

    double worst = 0.0;
    double level = 0.0;

    for (int t = 0; t < 3000; t++)
    {
        if (c->shift_every && t > 0 && t % c->shift_every == 0)
            level = level == 0.0 ? c->shift : 0.0;

        double x = randn(level, 1.0) * c->data_scale;
        if (c->outlier_every && t % c->outlier_every == c->outlier_every - 1)
            x = 50.0 * c->data_scale;

        bocpd_ultra_step(&cpd, x);
        reference_step(&ref, x);

        size_t n = bocpd_ultra_get_posterior(&cpd, posterior, REF_CAPACITY + 1);
        size_t longest = n > ref.n ? n : ref.n;
        double l1 = 0.0;
        double sum = 0.0;

        for (size_t i = 0; i < longest; i++)
            l1 += fabs((i < n ? posterior[i] : 0.0) - (i < ref.n ? ref.r[i] : 0.0));

        for (size_t i = 0; i < n; i++)
            sum += posterior[i];

        if (l1 > worst)
            worst = l1;

        /* Whatever is dropped or merged, what is left has to add up to 1. This
         * is far tighter than the comparison above, and it is what notices a run
         * that was dropped from the distribution but is still being scored. */
        if (fabs(sum - 1.0) > 1e-12)
        {
            printf("  %s: probabilities add up to 1 %+.3e at t=%d\n", c->name, sum - 1.0, t);
            bocpd_ultra_free(&cpd);
            return -1.0;
        }

        double density_error = fabs(log(cpd.predictive) - ref.ln_predictive);
        if (density_error > *worst_density)
            *worst_density = density_error;

        /* MAP can legitimately differ on a near tie, so compare what it points
         * at. A run that has outgrown the capacity is reported by its length,
         * and its probability is in the last slot. */
        size_t slot = cpd.map_runlength < n ? cpd.map_runlength : n - 1;
        double reported = slot < ref.n ? ref.r[slot] : 0.0;
        size_t length = slot < ref.n ? ref.count[slot] : cpd.map_runlength;
        double highest = 0.0;
        for (size_t i = 0; i < ref.n; i++)
            if (ref.r[i] > highest)
                highest = ref.r[i];

        if (fabs(cpd.p_changepoint - ref.p_changepoint) > 1e-6 ||
            reported < highest - 1e-5 || cpd.map_runlength != length)
        {
            printf("  %s: diverged at t=%d: p %.9f vs %.9f, MAP %zu holds %.9f of %.9f "
                   "and is %zu long\n",
                   c->name, t, cpd.p_changepoint, ref.p_changepoint,
                   cpd.map_runlength, reported, highest, length);
            bocpd_ultra_free(&cpd);
            return -1.0;
        }

        if (cpd.map_runlength > *longest_run)
            *longest_run = cpd.map_runlength;
    }

    bocpd_ultra_free(&cpd);
    return worst;
}

/*
 * Capacity 32 runs through every path that bookkeeping can break: stationary data
 * reaches capacity at once and stays there, a run is merged into the last slot on
 * every step, and the state arrays are copied back up every 32 steps.
 *
 * Capacities 40 and 104 are not powers of two, and each holds more run lengths
 * than the head has room to move through, so the copy back up overlaps itself.
 *
 * The cases marked as outgrowing follow a run past the capacity. On stationary
 * data it is one run from the start. A shift of 5 ends it at once, and the next
 * run outgrows the capacity in its turn. A shift of 1 is weak enough for the old
 * run and the new one to meet in the last slot while both still count, and the
 * outliers end a long run in a single step.
 *
 * With a change expected every 8 observations, no run holds much probability.
 * The most likely run length keeps moving between 0, a recent run and the last
 * slot, which is often second to a changepoint and ahead of every other run.
 * No other case gets into that state.
 */
static int test_matches_exact_reference(void)
{
    printf("=== Test: Matches Exact Reference ===\n");

    const double max_l1 = 1e-4;
    const double max_density_error = 1e-5;
    const bocpd_prior_t unit = {0.0, 1.0, 1.0, 1.0};
    const bocpd_prior_t wide = {0.0, 1.0, 1.0, 1e12};
    const bocpd_prior_t uneven = {-1.0, 5.0, 0.6, 3.0};
    const reference_case_t cases[] = {
        {"stationary at capacity", 32, 100.0, 1.0, 0, 5.0, 0, unit, 1},
        {"capacity 40, stationary", 40, 100.0, 1.0, 0, 5.0, 0, unit, 1},
        {"capacity 32, shifts", 32, 100.0, 1.0, 100, 5.0, 0, unit, 1},
        {"capacity 32, 1 sd shifts", 32, 100.0, 1.0, 150, 1.0, 0, unit, 1},
        {"capacity 32, hazard 1/8", 32, 8.0, 1.0, 0, 5.0, 0, unit, 1},
        {"capacity 104, shifts", 100, 100.0, 1.0, 100, 5.0, 0, unit, 0},
        {"stationary, long runs", 256, 250.0, 1.0, 0, 5.0, 0, unit, 1},
        {"mean shifts", 256, 100.0, 1.0, 100, 5.0, 0, unit, 0},
        {"50 sigma outliers", 64, 100.0, 1.0, 0, 5.0, 97, unit, 1},
        {"data scale 1e6", 256, 100.0, 1e6, 100, 5.0, 0, wide, 0},
        {"uneven prior", 128, 50.0, 1.0, 100, 5.0, 0, uneven, 0},
        {"uneven prior, outgrown", 48, 50.0, 1.0, 400, 1.5, 0, uneven, 1},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    int failed = 0;

    for (size_t c = 0; c < n_cases; c++)
    {
        double worst = 0.0;
        double worst_density = 0.0;
        size_t longest_run = 0;

        for (unsigned seed = 1; seed <= 3; seed++)
        {
            double l1 = compare_with_reference(&cases[c], 7000 + seed, &worst_density,
                                               &longest_run);
            if (l1 < 0.0)
            {
                failed = 1;
                worst = HUGE_VAL;
                break;
            }
            if (l1 > worst)
                worst = l1;
        }

        printf("  %-24s worst L1 %.2e, log density off by %.2e, longest run %zu\n",
               cases[c].name, worst, worst_density, longest_run);
        if (worst > max_l1 || worst_density > max_density_error)
            failed = 1;

        /* Rounded up, as the library rounds the capacity it is asked for */
        if (cases[c].outgrows && longest_run <= ((cases[c].max_run + 7) & ~(size_t)7))
        {
            printf("  %s: no run was followed past the capacity\n", cases[c].name);
            failed = 1;
        }
    }

    if (failed)
    {
        printf("FAIL: posterior or predictive differs from the exact reference\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * The two runs of the last slot are scored by arithmetic of their own, and that
 * has to stay exact where the vector loop's would not: at an alpha in the
 * millions, and for a step of any size. A change is made all but impossible
 * here, so the older of the two holds the whole distribution and `predictive`
 * is its density.
 *
 * Alpha in the millions. A run that long would take too long to feed in, so the
 * prior carries its weight: over twenty million observations. Beta starts 300
 * short of 2^23 x sqrt(2) and passes it a few hundred observations in. The
 * library's fast log splits its argument at a power of two times sqrt(2), where
 * its error changes sign. Taking the growth of beta as the difference of two
 * such logs is therefore at its worst as beta crosses, and alpha multiplies the
 * error by twelve million.
 *
 * A large step. With an ordinary prior and 40 observations in the run, one that
 * lies 8 standard deviations out more than doubles beta. Its growth is then
 * computed another way, and the run is still the whole distribution afterwards.
 *
 * The comparison starts at the first observation, when the run is still new and
 * its log of beta is the prior's. That log has to be taken by the same fast log
 * as every later one. With an exact log there, the two do not err alike, and
 * alpha multiplies what is left: 2e-4 in the first density of this prior.
 */
static int test_long_run_stays_exact(void)
{
    printf("=== Test: Long Run Stays Exact ===\n");

    enum { MAX_RUN = 32, N_OBS = 1500, STEP_AT = 40 };
    const double max_error = 1e-6;
    const double near_split = 8388608.0 * 1.4142135623730951 - 300.0;
    const struct { const char *name; bocpd_prior_t prior; int step_at; } cases[] = {
        {"alpha near 12 million", {0.0, 2.0 * near_split, near_split, near_split}, -1},
        {"observation 8 sd out", {0.0, 1.0, 1.0, 1.0}, STEP_AT},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    static reference_t ref;
    int failed = 0;

    for (size_t c = 0; c < n_cases; c++)
    {
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 1e12, cases[c].prior, MAX_RUN) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        reference_init(&ref, 1e12, cases[c].prior, cpd.capacity);
        srand(4000 + (unsigned)c);
        randn_reset();

        double worst = 0.0;

        for (int t = 0; t < N_OBS; t++)
        {
            double x = t == cases[c].step_at ? 8.0 : randn(0.0, 1.0);

            bocpd_ultra_step(&cpd, x);
            reference_step(&ref, x);

            double error = fabs(log(cpd.predictive) - ref.ln_predictive);
            if (error > worst)
                worst = error;
        }

        /* One run from the first observation to the last, followed past the
         * capacity: that is the run whose density was compared */
        size_t run_length = cpd.map_runlength;
        bocpd_ultra_free(&cpd);

        printf("  %-22s log density off by %.2e over %d steps\n", cases[c].name, worst,
               N_OBS);
        if (worst > max_error || run_length != (size_t)N_OBS)
            failed = 1;
    }

    if (failed)
    {
        printf("FAIL: a long run is not scored exactly\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

static int test_posterior_accessor(void)
{
    printf("=== Test: Posterior Accessor ===\n");

    enum { MAX_RUN = 64 };
    bocpd_asm_t cpd;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    double posterior[MAX_RUN];
    double prefix[MAX_RUN];

    if (bocpd_ultra_init(&cpd, 50.0, prior, MAX_RUN) != 0)
    {
        printf("FAIL: Could not initialize BOCPD\n\n");
        return -1;
    }

    int ok = bocpd_ultra_get_posterior(&cpd, posterior, MAX_RUN) == 1 &&
             posterior[0] == 1.0 && bocpd_ultra_get_predictive(&cpd) == 1.0;

    ok = ok && bocpd_ultra_get_posterior(NULL, posterior, MAX_RUN) == 0 &&
         bocpd_ultra_get_posterior(&cpd, NULL, MAX_RUN) == 0;

    srand(31337);
    randn_reset();

    int past_capacity = 0;

    for (int t = 0; ok && t < 1000; t++)
    {
        bocpd_ultra_step(&cpd, randn(t < 500 ? 0.0 : 4.0, 1.0));

        size_t n = bocpd_ultra_get_posterior(&cpd, posterior, MAX_RUN);
        double sum = 0.0;
        size_t map = 0;

        for (size_t i = 0; i < n; i++)
        {
            sum += posterior[i];
            ok = ok && posterior[i] >= 0.0;
            if (posterior[i] > posterior[map])
                map = i;
        }

        /* A run that has outgrown the capacity is reported by its length, and
         * its probability is the last entry */
        size_t reported = cpd.map_runlength < n ? cpd.map_runlength : n - 1;

        past_capacity += cpd.map_runlength >= n;
        ok = ok && n == cpd.active_len && n <= cpd.capacity &&
             fabs(sum - 1.0) < 1e-12 && map == reported;

        /* A short buffer gets the same values, just fewer of them */
        size_t short_len = n / 2;
        ok = ok && bocpd_ultra_get_posterior(&cpd, prefix, short_len) == short_len &&
             memcmp(prefix, posterior, short_len * sizeof(double)) == 0;
    }

    bocpd_ultra_free(&cpd);

    /* Both halves of the series are longer than the capacity */
    ok = ok && past_capacity > 0;

    if (!ok)
    {
        printf("FAIL: accessor disagrees with the detector\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

static int same_outputs(const bocpd_asm_t *a, const bocpd_asm_t *b)
{
    return a->active_len == b->active_len && a->t == b->t &&
           a->map_runlength == b->map_runlength &&
           memcmp(&a->p_changepoint, &b->p_changepoint, sizeof(double)) == 0;
}

/*
 * Pool detectors share one set of tables, and a reset clears nothing but the
 * bookkeeping. Neither may change a result, so these are bit-exact comparisons.
 * Running far past the capacity covers the copy-back as well.
 */
static int test_pool_and_reset_match_fresh(void)
{
    printf("=== Test: Pool And Reset Match A Fresh Detector ===\n");

    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_asm_t fresh;
    bocpd_asm_t reused;
    bocpd_pool_t pool;

    if (bocpd_ultra_init(&fresh, 100.0, prior, 32) != 0 ||
        bocpd_ultra_init(&reused, 100.0, prior, 32) != 0 ||
        bocpd_pool_init(&pool, 3, 100.0, prior, 32) != 0)
    {
        printf("FAIL: Could not initialize detectors\n\n");
        return -1;
    }

    /* Leave stale state behind, including a NaN, then wipe it */
    srand(99);
    randn_reset();
    for (int t = 0; t < 500; t++)
        bocpd_ultra_step(&reused, t == 250 ? NAN : randn(3.0, 2.0));
    bocpd_ultra_reset(&reused);

    int ok = 1;
    srand(1234);
    randn_reset();

    for (int t = 0; ok && t < 2000; t++)
    {
        double x = randn(t / 300 % 2 ? 5.0 : 0.0, 1.0);

        bocpd_ultra_step(&fresh, x);
        bocpd_ultra_step(&reused, x);
        ok = same_outputs(&fresh, &reused);

        for (size_t d = 0; d < pool.n_detectors; d++)
        {
            bocpd_asm_t *det = bocpd_pool_get(&pool, d);
            bocpd_ultra_step(det, x);
            ok = ok && same_outputs(&fresh, det);
        }
    }

    bocpd_ultra_free(&fresh);
    bocpd_ultra_free(&reused);
    bocpd_pool_free(&pool);

    if (!ok)
    {
        printf("FAIL: outputs differ\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * A non-finite observation has to leave the detector working: every output stays
 * a valid probability, and the observations after it are tracked as a new run.
 * A NaN or infinity must also restart the detector on the spot.
 *
 * The NAN macro has its sign bit clear, but the NaN x86 arithmetic produces, for
 * 0.0 / 0.0 say, has it set, and the two do not behave alike in bit tricks. Two
 * bad values in a row matter as well: the second meets state the first left.
 *
 * Each case runs twice. With room to spare, every run is in the vector loop when
 * the bad value arrives. With a capacity of 64, the run has outgrown it by then
 * and is the one handled on its own.
 */
static int test_non_finite_input(void)
{
    printf("=== Test: Non-Finite Input ===\n");

    enum { MAX_RUN = 1024, SMALL_RUN = 64, N_BEFORE = 300, N_AFTER = 30 };
    static double posterior[MAX_RUN];
    const size_t max_runs[] = {MAX_RUN, SMALL_RUN};
    const double negative_nan = copysign(NAN, -1.0);
    const struct { int count; double values[2]; } cases[] = {
        {1, {NAN, 0.0}},
        {1, {negative_nan, 0.0}},
        {1, {INFINITY, 0.0}},
        {1, {-INFINITY, 0.0}},
        {1, {1e300, 0.0}},
        {1, {-1e300, 0.0}},
        {2, {INFINITY, INFINITY}},
        {2, {INFINITY, -INFINITY}},
        {2, {-INFINITY, -INFINITY}},
        {2, {negative_nan, INFINITY}},
        {2, {1e300, -1e300}},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    for (size_t c = 0; c < 2 * n_cases; c++)
    {
        const size_t max_run = max_runs[c / n_cases];
        const int n_bad = cases[c % n_cases].count;
        const double *bad = cases[c % n_cases].values;
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 250.0, prior, max_run) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        srand(555);
        randn_reset();

        size_t longest_before = 0;
        int ok = 1;
        for (int t = 0; ok && t < N_BEFORE + n_bad + N_AFTER; t++)
        {
            int is_bad = t >= N_BEFORE && t < N_BEFORE + n_bad;
            double x = is_bad ? bad[t - N_BEFORE] : randn(0.0, 1.0);

            bocpd_ultra_step(&cpd, x);

            size_t n = bocpd_ultra_get_posterior(&cpd, posterior, MAX_RUN);
            double sum = 0.0;
            for (size_t i = 0; i < n; i++)
                sum += posterior[i];

            ok = cpd.p_changepoint >= 0.0 && cpd.p_changepoint <= 1.0 + 1e-12 &&
                 fabs(sum - 1.0) < 1e-9 && cpd.t == (size_t)t + 1 &&
                 cpd.predictive > 0.0 && isfinite(cpd.predictive);

            if (!isfinite(x))
                ok = ok && cpd.active_len == 1 && cpd.map_runlength == 0 &&
                     cpd.p_changepoint == 1.0 && cpd.predictive == 1.0;

            if (t < N_BEFORE && cpd.map_runlength > longest_before)
                longest_before = cpd.map_runlength;
        }

        size_t map = bocpd_ultra_get_map(&cpd);
        bocpd_ultra_free(&cpd);

        /* The small capacity is there to have a run outgrow it first */
        if (max_run == SMALL_RUN)
            ok = ok && longest_before > SMALL_RUN;

        if (!ok || map < N_AFTER - 3 || map > N_AFTER + 3)
        {
            printf("FAIL: capacity %zu, %d bad value(s) starting with %g left outputs "
                   "valid=%d, MAP %zu, expected about %d\n\n",
                   max_run, n_bad, bad[0], ok, map, N_AFTER);
            return -1;
        }
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * Changing the units of the data, with the prior to match, changes nothing about
 * the problem. Scaling x by s moves every log density by the same -ln(s), so the
 * number of run lengths kept must not move with it.
 */
static int test_units_do_not_change_truncation(void)
{
    printf("=== Test: Units Do Not Change Truncation ===\n");

    const double scales[] = {1e-6, 1.0, 1e6, 1e9};
    const size_t n_scales = sizeof(scales) / sizeof(scales[0]);
    double baseline = 0.0;
    int ok = 1;

    for (size_t q = 0; q < n_scales; q++)
    {
        double s = scales[q];
        bocpd_prior_t prior = {0.0, 1.0, 1.0, s * s};
        bocpd_asm_t cpd;

        if (bocpd_ultra_init(&cpd, 250.0, prior, 1024) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }

        srand(4242);
        randn_reset();

        double active_sum = 0.0;
        const int n_obs = 5000;

        for (int t = 0; t < n_obs; t++)
        {
            bocpd_ultra_step(&cpd, randn(t / 500 % 2 ? 6.0 : 0.0, 1.0) * s);
            active_sum += (double)cpd.active_len;
        }

        bocpd_ultra_free(&cpd);

        double mean_active = active_sum / n_obs;
        printf("  scale %-8g mean active %.1f\n", s, mean_active);

        if (s == 1.0)
            baseline = mean_active;
        else if (baseline > 0.0)
            ok = ok && fabs(mean_active - baseline) < 0.01 * baseline;
    }

    if (!ok)
    {
        printf("FAIL: active length depends on the units of the data\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

static int test_invalid_config(void)
{
    printf("=== Test: Invalid Configuration ===\n");

    const bocpd_prior_t good = {0.0, 1.0, 1.0, 1.0};
    const bocpd_prior_t bad[] = {
        {0.0, 0.0, 1.0, 1.0},
        {0.0, -1.0, 1.0, 1.0},
        {0.0, 1.0, 0.0, 1.0},
        {0.0, 1.0, 1.0, 0.0},
        {0.0, 1.0, 1.0, -1.0},
        {0.0, 1.0, NAN, 1.0},
    };
    const size_t n_bad = sizeof(bad) / sizeof(bad[0]);
    bocpd_asm_t cpd;
    bocpd_pool_t pool;
    int ok = 1;

    for (size_t i = 0; i < n_bad; i++)
    {
        ok = ok && bocpd_ultra_init(&cpd, 100.0, bad[i], 64) == -1;
        ok = ok && bocpd_pool_init(&pool, 4, 100.0, bad[i], 64) == -1;
    }

    ok = ok && bocpd_ultra_init(&cpd, 0.0, good, 64) == -1;
    ok = ok && bocpd_ultra_init(&cpd, 100.0, good, 8) == -1;

    /* A grid needs detectors, a ratio above 1, and ends that a double can hold */
    bocpd_grid_t grid;

    for (size_t i = 0; i < n_bad; i++)
        ok = ok && bocpd_grid_init(&grid, 5, 10.0, 100.0, bad[i], 64) == -1;

    ok = ok && bocpd_grid_init(NULL, 5, 10.0, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 0, 10.0, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 5, 1.0, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 5, 0.1, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 5, NAN, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 5, INFINITY, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 100, 1e10, 100.0, good, 64) == -1;

    /* Sizes no machine can hold are refused before anything is computed from
     * them. A negative count passed by mistake arrives as one of these. */
    ok = ok && bocpd_ultra_init(&cpd, 100.0, good, SIZE_MAX) == -1;
    ok = ok && bocpd_ultra_init(&cpd, 100.0, good, SIZE_MAX / 2) == -1;
    ok = ok && bocpd_pool_init(&pool, 4, 100.0, good, SIZE_MAX) == -1;
    ok = ok && bocpd_pool_init(&pool, SIZE_MAX, 100.0, good, 64) == -1;
    ok = ok && bocpd_pool_init(&pool, SIZE_MAX / 64, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, 5, 10.0, 100.0, good, SIZE_MAX) == -1;
    ok = ok && bocpd_grid_init(&grid, SIZE_MAX / 64, 10.0, 100.0, good, 64) == -1;

    /* The dangerous count is the one whose byte total wraps round to almost
     * nothing: the allocation would succeed and the detectors be written past it */
    const size_t wraps = SIZE_MAX / sizeof(bocpd_asm_t) + 1;

    ok = ok && bocpd_pool_init(&pool, wraps, 100.0, good, 64) == -1;
    ok = ok && bocpd_grid_init(&grid, wraps, 10.0, 100.0, good, 64) == -1;

    if (!ok)
    {
        printf("FAIL: an invalid configuration was accepted\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * The capacity is the request rounded up to a multiple of 8, and never below 32,
 * whether the detector stands alone or sits in a pool or a grid. It was once
 * rounded up to a power of two, which could double the memory for nothing.
 */
static int test_capacity(void)
{
    printf("=== Test: Capacity ===\n");

    const struct { size_t asked; size_t expected; } cases[] = {
        {16, 32}, {32, 32}, {33, 40}, {100, 104},
        {1000, 1000}, {1024, 1024}, {1025, 1032},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    int ok = 1;

    for (size_t c = 0; c < n_cases; c++)
    {
        bocpd_asm_t cpd;
        bocpd_pool_t pool;
        bocpd_grid_t grid;

        if (bocpd_ultra_init(&cpd, 100.0, prior, cases[c].asked) != 0 ||
            bocpd_pool_init(&pool, 3, 100.0, prior, cases[c].asked) != 0 ||
            bocpd_grid_init(&grid, 3, 10.0, 100.0, prior, cases[c].asked) != 0)
        {
            printf("FAIL: Could not initialize detectors\n\n");
            return -1;
        }

        ok = ok && cpd.capacity == cases[c].expected &&
             pool.detectors[2].capacity == cases[c].expected &&
             grid.pool.detectors[2].capacity == cases[c].expected;

        bocpd_ultra_free(&cpd);
        bocpd_pool_free(&pool);
        bocpd_grid_free(&grid);
    }

    if (!ok)
    {
        printf("FAIL: a request did not get the capacity it should\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * A grid is a pool whose detectors start from different values of beta0. Each
 * must behave exactly as a detector created on its own with that value, and each
 * score must be the sum of the logarithms of that detector's predictive. Six
 * detectors, because the scores are updated four at a time and six leaves a
 * partial group.
 */
static int test_grid_matches_separate_detectors(void)
{
    printf("=== Test: Grid Matches Separate Detectors ===\n");

    enum { N = 6, MAX_RUN = 128, N_OBS = 2000, NAN_AT = 700 };
    const double ratio = 10.0;
    const double max_score_error = 1e-6;
    const bocpd_prior_t prior = {0.5, 2.0, 1.5, 3.0};
    bocpd_grid_t grid;
    bocpd_asm_t alone[N];
    double sum[N] = {0.0};
    double before[N];

    if (bocpd_grid_init(&grid, N, ratio, 100.0, prior, MAX_RUN) != 0)
    {
        printf("FAIL: Could not initialize the grid\n\n");
        return -1;
    }

    for (int i = 0; i < N; i++)
    {
        bocpd_prior_t own = prior;

        own.beta0 = prior.beta0 * pow(ratio, i - 0.5 * (N - 1));
        if (bocpd_ultra_init(&alone[i], 100.0, own, MAX_RUN) != 0)
        {
            printf("FAIL: Could not initialize BOCPD\n\n");
            return -1;
        }
    }

    int ok = grid.n_detectors == N && grid.best == (N - 1) / 2;
    double worst = 0.0;

    srand(2024);
    randn_reset();

    for (int t = 0; ok && t < N_OBS; t++)
    {
        double x = t == NAN_AT ? NAN : randn(t / 250 % 2 ? 4.0 : 0.0, 1.0);

        memcpy(before, grid.score, sizeof(before));
        bocpd_grid_step(&grid, x);

        for (int i = 0; i < N; i++)
        {
            const bocpd_asm_t *member = &grid.pool.detectors[i];

            bocpd_ultra_step(&alone[i], x);
            sum[i] += log(alone[i].predictive);

            ok = ok && same_outputs(&alone[i], member) &&
                 memcmp(&alone[i].predictive, &member->predictive, sizeof(double)) == 0;

            double error = fabs(grid.score[i] - sum[i]);
            if (error > worst)
                worst = error;

            /* No detector may score higher than the one the grid points at */
            ok = ok && grid.score[i] <= grid.score[grid.best];
        }

        /* A NaN restarts every detector and must not move any score */
        if (t == NAN_AT)
            ok = ok && memcmp(before, grid.score, sizeof(before)) == 0 &&
                 bocpd_grid_best(&grid)->active_len == 1;

        ok = ok && bocpd_grid_best(&grid) == &grid.pool.detectors[grid.best];
    }

    printf("  largest difference between a score and the summed logarithms: %.2e\n", worst);
    ok = ok && worst <= max_score_error;

    /* A reset clears the scores and leaves each detector its own beta0 */
    bocpd_grid_reset(&grid);
    ok = ok && grid.best == (N - 1) / 2;

    for (int i = 0; i < N; i++)
    {
        bocpd_ultra_reset(&alone[i]);
        ok = ok && grid.score[i] == 0.0;
    }

    for (int t = 0; ok && t < 300; t++)
    {
        double x = randn(0.0, 1.0);

        bocpd_grid_step(&grid, x);
        for (int i = 0; i < N; i++)
        {
            bocpd_ultra_step(&alone[i], x);
            ok = ok && same_outputs(&alone[i], &grid.pool.detectors[i]);
        }
    }

    for (int i = 0; i < N; i++)
        bocpd_ultra_free(&alone[i]);
    bocpd_grid_free(&grid);

    /* A freed grid, and no grid at all, are safe to pass */
    bocpd_grid_step(&grid, 1.0);
    bocpd_grid_reset(&grid);
    bocpd_grid_free(&grid);
    bocpd_grid_step(NULL, 1.0);
    bocpd_grid_reset(NULL);
    bocpd_grid_free(NULL);

    if (!ok)
    {
        printf("FAIL: the grid disagrees with separate detectors\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/*
 * What a grid is for: its choice follows the scale of the data. Multiplying the
 * data by 10 multiplies its variance by 100, which is two detectors along a grid
 * spaced by factors of 10, and changes nothing else about the problem. So the
 * second grid must choose two detectors higher and rank the rest the same way.
 */
static int test_grid_follows_scale(void)
{
    printf("=== Test: Grid Follows The Scale Of The Data ===\n");

    enum { N = 9, MIDDLE = N / 2, MAX_RUN = 256, N_OBS = 3000, MOVED = 2 };
    const double max_difference = 1e-4;
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_grid_t unit;
    bocpd_grid_t tenfold;

    if (bocpd_grid_init(&unit, N, 10.0, 100.0, prior, MAX_RUN) != 0 ||
        bocpd_grid_init(&tenfold, N, 10.0, 100.0, prior, MAX_RUN) != 0)
    {
        printf("FAIL: Could not initialize the grids\n\n");
        return -1;
    }

    srand(77);
    randn_reset();

    for (int t = 0; t < N_OBS; t++)
    {
        double x = randn(t / 300 % 2 ? 5.0 : 0.0, 1.0);

        bocpd_grid_step(&unit, x);
        bocpd_grid_step(&tenfold, 10.0 * x);
    }

    /* The runs have unit variance, so the choice belongs within one detector of
     * beta0 = 1, which is the middle of the first grid */
    int ok = unit.best + 1 >= MIDDLE && unit.best <= MIDDLE + 1 &&
             tenfold.best == unit.best + MOVED;

    double worst = 0.0;
    for (size_t i = 0; i + MOVED < N; i++)
    {
        double behind = unit.score[i] - unit.score[unit.best];
        double behind_tenfold = tenfold.score[i + MOVED] - tenfold.score[tenfold.best];

        if (fabs(behind - behind_tenfold) > worst)
            worst = fabs(behind - behind_tenfold);
    }

    printf("  data as it is chose beta0 = %g, data x 10 chose beta0 = %g\n",
           bocpd_grid_best(&unit)->prior.beta0, bocpd_grid_best(&tenfold)->prior.beta0);
    printf("  largest difference between the two rankings: %.2e\n", worst);
    ok = ok && worst <= max_difference;

    bocpd_grid_free(&unit);
    bocpd_grid_free(&tenfold);

    if (!ok)
    {
        printf("FAIL: the choice did not follow the scale\n\n");
        return -1;
    }

    printf("PASS\n\n");
    return 0;
}

/* Bit n is set once a detector has run with its locals at 16*n mod 32. */
static unsigned stack_offsets_seen = 0;

/*
 * Runs a detector with everything a caller normally keeps on the stack. Called
 * through a volatile pointer so it can never be inlined: it needs its own frame
 * for the stack shifts in test_stack_alignment() to reach it.
 */
static int run_detector_on_stack(void)
{
    bocpd_asm_t cpd;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    stack_offsets_seen |= 1u << (((uintptr_t)&cpd >> 4) & 1);

    if (bocpd_ultra_init(&cpd, 100.0, prior, 64) != 0)
        return -1;

    for (int t = 0; t < 200; t++)
        bocpd_ultra_step(&cpd, (double)(t % 7) * 0.25);

    int ok = cpd.active_len > 0 && cpd.t == 200;
    bocpd_ultra_free(&cpd);
    return ok ? 0 : -1;
}

static int (*volatile run_on_stack)(void) = run_detector_on_stack;

/*
 * Both ABIs only guarantee 16-byte stack alignment at a call, and MinGW GCC
 * cannot realign past that, so an aligned 32-byte move on a local faults
 * whenever RSP sits at 16 mod 32. Compilers round alloca() sizes differently,
 * so the sizes are varied, and on Windows the test checks it really reached
 * both offsets; otherwise a build with this bug could pass by luck of where the
 * stack began. Elsewhere the check is skipped: a compiler that realigns frames
 * pins the callee's locals to one offset, and so cannot have this bug to find.
 */
static int test_stack_alignment(void)
{
    printf("=== Test: Stack Alignment ===\n");

    for (size_t size = 16; size <= 128; size += 16)
    {
        volatile char *shift = STACK_SHIFT(size);
        shift[0] = 0;

        if (run_on_stack() != 0)
        {
            printf("FAIL: detector misbehaved after a %zu byte shift\n\n", size);
            return -1;
        }
    }

#ifdef _WIN32
    if (stack_offsets_seen != 3)
    {
        printf("FAIL: only reached stack offset mask %u, expected both\n\n",
               stack_offsets_seen);
        return -1;
    }
#endif

    printf("PASS: detector survived every stack shift\n\n");
    return 0;
}

static void benchmark_throughput(void)
{
    printf("\n=== Benchmark: AVX2 Throughput ===\n");
    fflush(stdout);

    bocpd_asm_t cpd;
    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    
    printf("Initializing detector...\n");
    fflush(stdout);
    
    bocpd_ultra_init(&cpd, 250.0, prior, 2000);

    printf("Generating data...\n");
    fflush(stdout);

    srand(11111);

    const int n_samples = 500;
    double *data = malloc(n_samples * sizeof(double));
    for (int i = 0; i < n_samples; i++)
    {
        data[i] = randn(0.0, 1.0);
    }

    printf("Warming up...\n");
    fflush(stdout);

    /* Warm up */
    for (int i = 0; i < 100; i++)
    {
        bocpd_ultra_step(&cpd, data[i % n_samples]);
        if (i % 20 == 0) {
            printf("  warmup step %d, active_len=%zu\n", i, cpd.active_len);
            fflush(stdout);
        }
    }
    
    printf("Resetting...\n");
    fflush(stdout);
    
    bocpd_ultra_reset(&cpd);

    /* Timed run */
    double start = get_time_ms();

    for (int i = 0; i < n_samples; i++)
    {
        bocpd_ultra_step(&cpd, data[i]);
    }

    double end = get_time_ms();
    double elapsed_ms = end - start;
    double per_sample_us = elapsed_ms * 1000.0 / n_samples;

    printf("Processed %d samples in %.2f ms\n", n_samples, elapsed_ms);
    printf("Per-sample: %.2f us\n", per_sample_us);
    printf("Throughput: %.0f samples/sec\n", n_samples / (elapsed_ms / 1000.0));
    printf("Active run lengths at end: %zu\n", cpd.active_len);

    free(data);
    bocpd_ultra_free(&cpd);
}

static void benchmark_multiple_instruments_old(void)
{
    printf("\n=== Benchmark: Multi-Instrument (Individual Alloc) ===\n");

    const int n_instruments = 100;
    const int n_steps = 100;

    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    printf("Allocating %d detectors individually...\n", n_instruments);
    fflush(stdout);

    double alloc_start = get_time_ms();

    bocpd_asm_t *cpds = malloc(n_instruments * sizeof(bocpd_asm_t));
    for (int i = 0; i < n_instruments; i++)
    {
        if (i % 20 == 0) {
            printf("  Alloc detector %d/%d\n", i, n_instruments);
            fflush(stdout);
        }
        bocpd_ultra_init(&cpds[i], 250.0, prior, 500);
    }

    double alloc_end = get_time_ms();
    printf("Individual allocation time: %.2f ms\n", alloc_end - alloc_start);
    fflush(stdout);

    /* Generate test data */
    printf("Generating test data...\n");
    fflush(stdout);
    
    srand(22222);
    randn_reset();
    double **data = malloc(n_instruments * sizeof(double *));
    for (int i = 0; i < n_instruments; i++)
    {
        data[i] = malloc(n_steps * sizeof(double));
        for (int t = 0; t < n_steps; t++)
        {
            data[i][t] = randn(0.0, 1.0);
        }
    }

    printf("Running processing benchmark...\n");
    fflush(stdout);

    /* Timed run */
    double start = get_time_ms();

    for (int t = 0; t < n_steps; t++)
    {
        if (t % 20 == 0) {
            printf("  Step %d/%d\n", t, n_steps);
            fflush(stdout);
        }
        for (int i = 0; i < n_instruments; i++)
        {
            bocpd_ultra_step(&cpds[i], data[i][t]);
        }
    }

    double end = get_time_ms();
    double elapsed_ms = end - start;

    printf("Processing time: %.2f ms\n", elapsed_ms);
    printf("Throughput: %.0f obs/sec\n", 
           (double)(n_instruments * n_steps) / (elapsed_ms / 1000.0));
    fflush(stdout);

    printf("Cleaning up...\n");
    fflush(stdout);

    /* Cleanup */
    for (int i = 0; i < n_instruments; i++)
    {
        free(data[i]);
        bocpd_ultra_free(&cpds[i]);
    }
    free(data);
    free(cpds);
    
    printf("Done with individual alloc benchmark!\n");
    fflush(stdout);
}

static void benchmark_multiple_instruments_pool(void)
{
    printf("\n=== Benchmark: Multi-Instrument (Pool Allocator) ===\n");

    const int n_instruments = 100;
    const int n_steps = 100;

    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_pool_t pool;

    printf("Allocating %d detectors via pool...\n", n_instruments);
    fflush(stdout);

    double alloc_start = get_time_ms();

    if (bocpd_pool_init(&pool, n_instruments, 250.0, prior, 500) != 0)
    {
        printf("FAIL: Could not initialize pool\n");
        return;
    }

    double alloc_end = get_time_ms();
    printf("Pool allocation time: %.2f ms\n", alloc_end - alloc_start);
    printf("Pool size: %.2f KB\n", pool.pool_size / 1024.0);

    /* Generate test data */
    srand(22222);
    randn_reset();
    double **data = malloc(n_instruments * sizeof(double *));
    for (int i = 0; i < n_instruments; i++)
    {
        data[i] = malloc(n_steps * sizeof(double));
        for (int t = 0; t < n_steps; t++)
        {
            data[i][t] = randn(0.0, 1.0);
        }
    }

    /* Timed run */
    double start = get_time_ms();

    for (int t = 0; t < n_steps; t++)
    {
        for (int i = 0; i < n_instruments; i++)
        {
            bocpd_asm_t *det = bocpd_pool_get(&pool, i);
            bocpd_ultra_step(det, data[i][t]);
        }
    }

    double end = get_time_ms();
    double elapsed_ms = end - start;
    double per_step_ms = elapsed_ms / n_steps;
    double per_instrument_us = (elapsed_ms * 1000.0) / (n_steps * n_instruments);

    printf("Processed %d instruments x %d steps = %d total updates\n",
           n_instruments, n_steps, n_instruments * n_steps);
    printf("Processing time: %.2f ms\n", elapsed_ms);
    printf("Per time step (all instruments): %.2f ms\n", per_step_ms);
    printf("Per instrument per step: %.2f us\n", per_instrument_us);
    printf("Throughput: %.0f obs/sec\n", 
           (double)(n_instruments * n_steps) / (elapsed_ms / 1000.0));

    /* Cleanup */
    for (int i = 0; i < n_instruments; i++)
    {
        free(data[i]);
    }
    free(data);
    
    bocpd_pool_free(&pool);
    
    printf("Done!\n");
}

static void benchmark_large_scale(void)
{
    printf("\n=== Benchmark: Large Scale (380 Instruments x 500 Steps) ===\n");

    const int n_instruments = 380;
    const int n_steps = 500;

    bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};
    bocpd_pool_t pool;

    printf("Allocating %d detectors via pool...\n", n_instruments);
    fflush(stdout);

    double alloc_start = get_time_ms();

    if (bocpd_pool_init(&pool, n_instruments, 250.0, prior, 500) != 0)
    {
        printf("FAIL: Could not initialize pool\n");
        return;
    }

    double alloc_end = get_time_ms();
    printf("Pool allocation time: %.2f ms\n", alloc_end - alloc_start);
    printf("Pool size: %.2f MB\n", pool.pool_size / (1024.0 * 1024.0));

    /* Generate test data */
    printf("Generating test data...\n");
    srand(33333);
    randn_reset();
    double **data = malloc(n_instruments * sizeof(double *));
    for (int i = 0; i < n_instruments; i++)
    {
        data[i] = malloc(n_steps * sizeof(double));
        for (int t = 0; t < n_steps; t++)
        {
            /* Add a changepoint at t=250 for some instruments */
            if (i % 10 == 0 && t >= 250)
                data[i][t] = randn(3.0, 1.0);
            else
                data[i][t] = randn(0.0, 1.0);
        }
    }

    printf("Running benchmark...\n");
    fflush(stdout);

    /* Timed run */
    double start = get_time_ms();

    for (int t = 0; t < n_steps; t++)
    {
        for (int i = 0; i < n_instruments; i++)
        {
            bocpd_asm_t *det = bocpd_pool_get(&pool, i);
            bocpd_ultra_step(det, data[i][t]);
        }
    }

    double end = get_time_ms();
    double elapsed_ms = end - start;
    double per_step_ms = elapsed_ms / n_steps;
    double per_instrument_us = (elapsed_ms * 1000.0) / (n_steps * n_instruments);
    long total_updates = (long)n_instruments * n_steps;

    printf("\nResults:\n");
    printf("  Total updates: %ld\n", total_updates);
    printf("  Total time: %.2f ms\n", elapsed_ms);
    printf("  Per time step (all %d instruments): %.2f ms\n", n_instruments, per_step_ms);
    printf("  Per instrument per step: %.2f us\n", per_instrument_us);
    printf("  Throughput: %.0f obs/sec\n", 
           (double)total_updates / (elapsed_ms / 1000.0));

    /* Check for changepoint detections */
    int changes_detected = 0;
    for (int i = 0; i < n_instruments; i += 10)
    {
        bocpd_asm_t *det = bocpd_pool_get(&pool, i);
        /* The shift is 250 observations before the end, so MAP should be near 250 */
        if (det->map_runlength < 300)
            changes_detected++;
    }
    printf("  Changepoints detected: %d / %d instruments with shifts\n", 
           changes_detected, n_instruments / 10);

    /* Cleanup */
    for (int i = 0; i < n_instruments; i++)
    {
        free(data[i]);
    }
    free(data);
    
    bocpd_pool_free(&pool);
    
    printf("Done!\n");
}

int main(void)
{
    printf("BOCPD Ultra - AVX2 Test\n");
    printf("=============================\n\n");

    int failures = 0;

    /* Stack alignment, first so a fault here is not blamed on anything else */
    failures += (test_stack_alignment() != 0);

    /* Correctness tests */
    failures += (test_mean_shift() != 0);
    failures += (test_run_length_after_shift() != 0);
    failures += (test_stationary_data() != 0);
    failures += (test_run_longer_than_capacity() != 0);
    failures += (test_faint_change_at_small_capacity() != 0);
    failures += (test_matches_exact_reference() != 0);
    failures += (test_long_run_stays_exact() != 0);
    failures += (test_posterior_accessor() != 0);
    failures += (test_pool_and_reset_match_fresh() != 0);
    failures += (test_non_finite_input() != 0);
    failures += (test_units_do_not_change_truncation() != 0);
    failures += (test_invalid_config() != 0);
    failures += (test_capacity() != 0);
    failures += (test_grid_matches_separate_detectors() != 0);
    failures += (test_grid_follows_scale() != 0);

    /* Single detector throughput */
    benchmark_throughput();

    /* Compare individual vs pool allocation */
    benchmark_multiple_instruments_old();
    benchmark_multiple_instruments_pool();

    /* Large scale benchmark */
    benchmark_large_scale();

    printf("\n=== Summary ===\n");
    if (failures == 0)
    {
        printf("All tests passed!\n");
    }
    else
    {
        printf("%d test(s) failed\n", failures);
    }

    return failures;
}