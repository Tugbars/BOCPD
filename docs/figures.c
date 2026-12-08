/**
 * @file figures.c
 * @brief Produces the data behind the figures and numbers in the README.
 *
 *   figures accuracy             > accuracy.csv   every step of one series
 *   figures repeat               > repeat.csv     that series and 199 more like it
 *   figures speed [cpu] [label]  > speed.csv      time per observation
 *
 * figures.py turns the files into the images and the tables.
 *
 * Build it like the tests, from the repository root:
 *
 *   gcc -std=c11 -O3 -march=native -mavx2 -mfma -I include \
 *       docs/figures.c src/bocpd_ultra_opt_asm.c -o figures -lm
 *
 * MinGW also needs -Wa,-muse-unaligned-vector-move; see test/CMakeLists.txt.
 *
 * `cpu` is the logical CPU the speed run pins itself to, and `label` is free
 * text describing it, which ends up in the figure's subtitle. Pinning matters:
 * on a hybrid processor the two kinds of core differ several times over, and an
 * unpinned process moves between them. Pinning is only implemented for Windows;
 * elsewhere start the program under taskset or similar.
 */

/*
 * The textbook implementation and the random number generator come from the
 * benchmark, so the baseline timed here is the one test_naiveBench reports
 * against. Its main() is renamed out of the way.
 */
#define main test_naiveBench_main
#include "../test/test_naiveBench.c"
#undef main

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

/*=============================================================================
 * EXACT REFERENCE
 *
 * The recursion of Adams & MacKay with nothing left out: every run length since
 * the first observation is kept, and the probabilities are carried as logarithms
 * so that none of them underflows. It shares no code with the library. Each step
 * costs time proportional to the number of observations so far, which is why
 * nobody runs it this way, and why it can serve as the truth.
 *=============================================================================*/

typedef struct {
    size_t n;                 /* run lengths 0 .. n-1 are alive */
    double hazard;
    bocpd_prior_t prior;
    double *log_p;            /* ln P(run length = i) */
    double *joint;
    double *mu, *kappa, *alpha, *beta;
} exact_t;

static int exact_init(exact_t *e, double hazard_lambda, bocpd_prior_t prior, size_t n_steps)
{
    size_t slots = n_steps + 2;

    memset(e, 0, sizeof(*e));
    e->hazard = 1.0 / hazard_lambda;
    e->prior = prior;
    e->log_p = calloc(slots, sizeof(double));
    e->joint = calloc(slots, sizeof(double));
    e->mu = calloc(slots, sizeof(double));
    e->kappa = calloc(slots, sizeof(double));
    e->alpha = calloc(slots, sizeof(double));
    e->beta = calloc(slots, sizeof(double));
    if (!e->log_p || !e->joint || !e->mu || !e->kappa || !e->alpha || !e->beta)
        return -1;

    e->n = 1;
    e->log_p[0] = 0.0;
    e->mu[0] = prior.mu0;
    e->kappa[0] = prior.kappa0;
    e->alpha[0] = prior.alpha0;
    e->beta[0] = prior.beta0;
    return 0;
}

static void exact_free(exact_t *e)
{
    free(e->log_p);
    free(e->joint);
    free(e->mu);
    free(e->kappa);
    free(e->alpha);
    free(e->beta);
    memset(e, 0, sizeof(*e));
}

static void exact_step(exact_t *e, double x)
{
    const size_t n = e->n;
    double highest = -HUGE_VAL;

    /* ln P(run length = i, x) */
    for (size_t i = 0; i < n; i++)
    {
        double sigma_sq = e->beta[i] * (e->kappa[i] + 1.0) / (e->alpha[i] * e->kappa[i]);

        e->joint[i] = e->log_p[i] + student_t_logpdf(x, e->mu[i], 2.0 * e->alpha[i], sigma_sq);
        if (e->joint[i] > highest)
            highest = e->joint[i];
    }

    /* Growth and changepoint together take all of the joint mass, so its sum is
     * also what the new distribution is normalized by. */
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += exp(e->joint[i] - highest);
    const double log_evidence = highest + log(sum);

    for (size_t i = n; i > 0; i--)
        e->log_p[i] = e->joint[i - 1] + log1p(-e->hazard) - log_evidence;
    e->log_p[0] = log(e->hazard);

    /* Run length i is run length i - 1 having absorbed x */
    for (size_t i = n; i > 0; i--)
    {
        double kappa = e->kappa[i - 1];
        double mu = e->mu[i - 1];
        double mu_new = (kappa * mu + x) / (kappa + 1.0);

        e->beta[i] = e->beta[i - 1] + 0.5 * (x - mu) * (x - mu_new);
        e->alpha[i] = e->alpha[i - 1] + 0.5;
        e->kappa[i] = kappa + 1.0;
        e->mu[i] = mu_new;
    }
    e->mu[0] = e->prior.mu0;
    e->kappa[0] = e->prior.kappa0;
    e->alpha[0] = e->prior.alpha0;
    e->beta[0] = e->prior.beta0;

    e->n = n + 1;
}

/*=============================================================================
 * ACCURACY
 *
 * Series whose changepoints are known, run through the library, the exact
 * reference and the textbook implementation side by side. Every series has the
 * segments below and its own noise.
 *=============================================================================*/

typedef struct {
    int length;
    double mean, sd;
    const char *change;       /* what changed on entering this segment */
} segment_t;

static const segment_t SEGMENTS[] = {
    {300, 0.0, 1.0, ""},
    {250, 3.0, 1.0, "mean +3\xCF\x83"},
    {300, 3.0, 3.0, "spread \xC3\x97" "3"},
    {250, 0.0, 3.0, "mean \xE2\x88\x92" "1\xCF\x83"},
    {250, 0.0, 0.5, "spread \xC3\xB7" "6"},
    {250, 1.5, 0.5, "mean +3\xCF\x83"},
};

enum {
    N_SEGMENTS = sizeof(SEGMENTS) / sizeof(SEGMENTS[0]),
    N_CHANGES = N_SEGMENTS - 1,
    N_STEPS = 1600,
    N_SERIES = 200,

    /* A change counts as detected once the most likely run starts within
     * DETECT_WITHIN observations of it for DETECT_FOR observations in a row. */
    DETECT_WITHIN = 20,
    DETECT_FOR = 10,

    /* p_changepoint is given this many observations after a change to rise */
    PEAK_WINDOW = 20,

    /* Once a segment is SETTLED observations old, a step whose most likely run
     * starts more than STRAY_BEYOND away from the segment's usual one is a stray */
    SETTLED = 60,
    STRAY_BEYOND = 3
};

#define ACCURACY_LAMBDA 250.0
#define ACCURACY_MAX_RUN 1024

typedef struct {
    int steps_within_3;       /* most likely run starts within 3 of the true start */
    int agrees_with_exact;    /* most likely run length is the exact distribution's */
    int detected_after[N_CHANGES];  /* observations into the new segment, -1 if never */
    int location_error[N_CHANGES];  /* where the change was put, less where it was */
    double peak_p[N_CHANGES]; /* highest p_changepoint soon after each change */
    int stray_steps;
    int stray_episodes;
    double worst_l1_exact;
    double worst_l1_same_rules;
} summary_t;

/**
 * @brief Run series number `series` and summarize how the library did on it.
 *
 * The series number is the seed, so every series has the same segments and
 * different noise. With print_steps the outputs of every step are printed too.
 */
static int run_series(int series, int print_steps, summary_t *summary)
{
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    /* For each step, the index of the first observation of the most likely run */
    static int run_start[N_STEPS];
    static double p_change[N_STEPS];
    static double posterior[ACCURACY_MAX_RUN];
    static int tally[N_STEPS + 1];

    bocpd_asm_t cpd;
    bocpd_naive_t textbook;
    exact_t exact;

    int total = 0;
    for (int s = 0; s < N_SEGMENTS; s++)
        total += SEGMENTS[s].length;
    if (total != N_STEPS)
        return 1;

    if (bocpd_ultra_init(&cpd, ACCURACY_LAMBDA, prior, ACCURACY_MAX_RUN) != 0)
        return 1;
    if (bocpd_naive_init(&textbook, ACCURACY_LAMBDA, prior.mu0, prior.kappa0,
                         prior.alpha0, prior.beta0, cpd.capacity) != 0 ||
        exact_init(&exact, ACCURACY_LAMBDA, prior, N_STEPS) != 0)
        return 1;

    memset(summary, 0, sizeof(*summary));

    if (print_steps)
    {
        printf("# series: %d\n", series);
        printf("# hazard_lambda: %g\n", ACCURACY_LAMBDA);
        printf("# max_run_length: %d\n", ACCURACY_MAX_RUN);
        printf("# prior: mu0 %g, kappa0 %g, alpha0 %g, beta0 %g\n",
               prior.mu0, prior.kappa0, prior.alpha0, prior.beta0);
        printf("t,x,mean,sd,change,true_run,map_run,p_changepoint,active_len,"
               "l1_exact,l1_same_rules,exact_map_run\n");
    }

    rng_seed((uint64_t)series);

    int t = 0;
    for (int s = 0, segment_start = 0; s < N_SEGMENTS; segment_start += SEGMENTS[s].length, s++)
    {
        for (int k = 0; k < SEGMENTS[s].length; k++, t++)
        {
            double x = SEGMENTS[s].mean + SEGMENTS[s].sd * rand_normal();

            bocpd_ultra_step(&cpd, x);
            bocpd_naive_step(&textbook, x);
            exact_step(&exact, x);

            size_t n = bocpd_ultra_get_posterior(&cpd, posterior, ACCURACY_MAX_RUN);

            /* Against the exact distribution: what the library keeps, and what
             * the exact one holds beyond it */
            double l1_exact = 0.0;
            size_t exact_map = 0;
            for (size_t i = 0; i < exact.n; i++)
            {
                double p = exp(exact.log_p[i]);

                l1_exact += (i < n) ? fabs(posterior[i] - p) : p;
                if (exact.log_p[i] > exact.log_p[exact_map])
                    exact_map = i;
            }

            /* Against the textbook code, which drops the run lengths the library drops */
            double l1_same_rules = 0.0;
            size_t longest = n > textbook.active_len ? n : textbook.active_len;
            for (size_t i = 0; i < longest; i++)
            {
                double a = i < n ? posterior[i] : 0.0;
                double b = i < textbook.active_len ? textbook.r[i] : 0.0;

                l1_same_rules += fabs(a - b);
            }

            /* A run of k observations ending at t began at t + 1 - k */
            run_start[t] = t + 1 - (int)cpd.map_runlength;
            p_change[t] = cpd.p_changepoint;

            summary->steps_within_3 += abs(run_start[t] - segment_start) <= 3;
            summary->agrees_with_exact += cpd.map_runlength == exact_map;
            if (l1_exact > summary->worst_l1_exact)
                summary->worst_l1_exact = l1_exact;
            if (l1_same_rules > summary->worst_l1_same_rules)
                summary->worst_l1_same_rules = l1_same_rules;

            if (print_steps)
                printf("%d,%.6f,%g,%g,%s,%d,%zu,%.6f,%zu,%.3e,%.3e,%zu\n",
                       t, x, SEGMENTS[s].mean, SEGMENTS[s].sd,
                       k == 0 ? SEGMENTS[s].change : "", k + 1, cpd.map_runlength,
                       p_change[t], cpd.active_len, l1_exact, l1_same_rules, exact_map);
        }
    }

    for (int s = 0, start = 0; s < N_SEGMENTS; start += SEGMENTS[s].length, s++)
    {
        const int length = SEGMENTS[s].length;
        const int *starts = run_start + start;

        /* Where the library puts the start of this segment for most of it */
        memset(tally, 0, sizeof(tally));
        int usual = starts[0];
        for (int j = 0; j < length; j++)
        {
            int v = starts[j] < 0 ? 0 : starts[j];

            tally[v]++;
            if (tally[v] > tally[usual] || (tally[v] == tally[usual] && v < usual))
                usual = v;
        }

        /* Steps where it is briefly somewhere else */
        int straying = 0;
        for (int j = SETTLED; j < length; j++)
        {
            int stray = abs(starts[j] - usual) > STRAY_BEYOND;

            summary->stray_steps += stray;
            summary->stray_episodes += stray && !straying;
            straying = stray;
        }

        if (s == 0)
            continue;

        const int c = s - 1;

        summary->location_error[c] = usual - start;

        summary->detected_after[c] = -1;
        for (int first = 0; first + DETECT_FOR <= length; first++)
        {
            int held = 1;
            for (int j = first; j < first + DETECT_FOR && held; j++)
                held = abs(starts[j] - start) <= DETECT_WITHIN;
            if (held)
            {
                summary->detected_after[c] = first + 1;
                break;
            }
        }

        for (int j = 0; j < PEAK_WINDOW; j++)
            if (p_change[start + j] > summary->peak_p[c])
                summary->peak_p[c] = p_change[start + j];
    }

    exact_free(&exact);
    bocpd_naive_free(&textbook);
    bocpd_ultra_free(&cpd);
    return 0;
}

/* Every step of the first series */
static int run_accuracy(void)
{
    summary_t summary;

    return run_series(1, 1, &summary);
}

/* All the series, one line each */
static int run_repeat(void)
{
    printf("# steps: %d\n", N_STEPS);
    printf("# detected_after: observations into the new segment until the most likely run\n");
    printf("#   starts within %d of the change for %d observations in a row; -1 if never\n",
           DETECT_WITHIN, DETECT_FOR);
    printf("# location_error: the start the most likely run has for most of the segment,\n");
    printf("#   less the true one\n");
    printf("# peak_p: highest p_changepoint in the %d observations after the change\n",
           PEAK_WINDOW);
    printf("# stray: steps at least %d observations into a segment where the most likely\n",
           SETTLED);
    printf("#   run starts more than %d away from the segment's usual start\n", STRAY_BEYOND);
    printf("series,steps_within_3,agrees_with_exact");
    for (int c = 1; c <= N_CHANGES; c++)
        printf(",detected_after_%d,location_error_%d,peak_p_%d", c, c, c);
    printf(",stray_steps,stray_episodes,worst_l1_exact,worst_l1_same_rules\n");

    for (int series = 1; series <= N_SERIES; series++)
    {
        summary_t s;

        if (run_series(series, 0, &s) != 0)
            return 1;

        printf("%d,%d,%d", series, s.steps_within_3, s.agrees_with_exact);
        for (int c = 0; c < N_CHANGES; c++)
            printf(",%d,%d,%.4f", s.detected_after[c], s.location_error[c], s.peak_p[c]);
        printf(",%d,%d,%.3e,%.3e\n", s.stray_steps, s.stray_episodes,
               s.worst_l1_exact, s.worst_l1_same_rules);
    }
    return 0;
}

/*=============================================================================
 * SPEED
 *
 * Time per observation with every run length alive, which is the most a given
 * max_run_length can cost. Stationary data keeps them all alive.
 *=============================================================================*/

static void cpu_brand(char *out, size_t size)
{
    unsigned int regs[12] = {0};

#ifdef _MSC_VER
    int r[4];
    __cpuid(r, (int)0x80000000u);
    if ((unsigned int)r[0] >= 0x80000004u)
        for (int leaf = 0; leaf < 3; leaf++)
        {
            __cpuid(r, (int)(0x80000002u + (unsigned int)leaf));
            memcpy(regs + 4 * leaf, r, sizeof(r));
        }
#else
    if (__get_cpuid_max(0x80000000u, NULL) >= 0x80000004u)
        for (unsigned int leaf = 0; leaf < 3; leaf++)
            __get_cpuid(0x80000002u + leaf, &regs[4 * leaf], &regs[4 * leaf + 1],
                        &regs[4 * leaf + 2], &regs[4 * leaf + 3]);
#endif

    char brand[sizeof(regs) + 1];
    memcpy(brand, regs, sizeof(regs));
    brand[sizeof(regs)] = '\0';

    const char *start = brand;
    while (*start == ' ')
        start++;
    snprintf(out, size, "%s", *start ? start : "unknown");
}

static const char *compiler_name(void)
{
    static char name[64];

#if defined(__clang__)
    snprintf(name, sizeof(name), "Clang %d.%d", __clang_major__, __clang_minor__);
#elif defined(__GNUC__)
    snprintf(name, sizeof(name), "GCC %d.%d", __GNUC__, __GNUC_MINOR__);
#elif defined(_MSC_VER)
    snprintf(name, sizeof(name), "MSVC %d.%02d", _MSC_VER / 100, _MSC_VER % 100);
#else
    snprintf(name, sizeof(name), "unknown");
#endif
    return name;
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

enum { N_CAPS = 8, PASSES = 7, REPS = 3, SAMPLES = PASSES * REPS };

#define SPEED_LAMBDA 100.0
#define N_DATA 65536

static double speed_data[N_DATA];
static size_t speed_pos = 0;

static double next_observation(void)
{
    return speed_data[speed_pos++ & (N_DATA - 1)];
}

static int run_speed(int cpu, const char *label)
{
    static const size_t CAPS[N_CAPS] = {32, 64, 128, 256, 512, 1024, 2048, 4096};
    const bocpd_prior_t prior = {0.0, 1.0, 1.0, 1.0};

    static bocpd_asm_t fast[N_CAPS];
    static bocpd_naive_t slow[N_CAPS];
    static double fast_ns[N_CAPS][SAMPLES], slow_ns[N_CAPS][SAMPLES];
    static double fast_active[N_CAPS], slow_active[N_CAPS];

#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (cpu >= 0)
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    Sleep(50);
#else
    (void)cpu;
#endif

    rng_seed(777);
    for (int i = 0; i < N_DATA; i++)
        speed_data[i] = rand_normal();

    /* Run every detector until all of its run lengths are alive */
    for (int c = 0; c < N_CAPS; c++)
    {
        if (bocpd_ultra_init(&fast[c], SPEED_LAMBDA, prior, CAPS[c]) != 0 ||
            bocpd_naive_init(&slow[c], SPEED_LAMBDA, prior.mu0, prior.kappa0,
                             prior.alpha0, prior.beta0, CAPS[c]) != 0)
            return 1;

        for (size_t i = 0; i < 3 * CAPS[c]; i++)
        {
            double x = next_observation();

            bocpd_ultra_step(&fast[c], x);
            bocpd_naive_step(&slow[c], x);
        }
    }

    /*
     * The passes visit every size in turn, so that a busy spell on the machine
     * touches a few samples of each size and not all the samples of one.
     */
    for (int pass = 0; pass < PASSES; pass++)
        for (int c = 0; c < N_CAPS; c++)
        {
            const size_t cap = CAPS[c];

            /* Whole trips of the library's moving head, so that every alignment
             * of its arrays is timed equally often */
            size_t fast_steps = cap * (2000000 / (cap * cap) + 1);
            size_t slow_steps = 1000000 / cap;

            for (int rep = 0; rep < REPS; rep++)
            {
                double active = 0.0;
                double t0 = get_time_ms();
                for (size_t i = 0; i < fast_steps; i++)
                {
                    active += (double)fast[c].active_len;
                    bocpd_ultra_step(&fast[c], next_observation());
                }
                double t1 = get_time_ms();

                fast_ns[c][pass * REPS + rep] = (t1 - t0) * 1e6 / (double)fast_steps;
                fast_active[c] = active / (double)fast_steps;

                active = 0.0;
                t0 = get_time_ms();
                for (size_t i = 0; i < slow_steps; i++)
                {
                    active += (double)slow[c].active_len;
                    bocpd_naive_step(&slow[c], next_observation());
                }
                t1 = get_time_ms();

                slow_ns[c][pass * REPS + rep] = (t1 - t0) * 1e6 / (double)slow_steps;
                slow_active[c] = active / (double)slow_steps;
            }
        }

    char brand[64];
    cpu_brand(brand, sizeof(brand));

    printf("# cpu: %s\n", brand);
    printf("# core: %s\n", label);
    printf("# compiler: %s\n", compiler_name());
    printf("# samples_per_point: %d\n", SAMPLES);
    printf("implementation,max_run_length,active_run_lengths,ns_median,ns_fastest\n");

    for (int c = 0; c < N_CAPS; c++)
    {
        qsort(fast_ns[c], SAMPLES, sizeof(double), compare_doubles);
        qsort(slow_ns[c], SAMPLES, sizeof(double), compare_doubles);

        printf("library,%zu,%.1f,%.2f,%.2f\n", CAPS[c], fast_active[c],
               fast_ns[c][SAMPLES / 2], fast_ns[c][0]);
        printf("textbook,%zu,%.1f,%.2f,%.2f\n", CAPS[c], slow_active[c],
               slow_ns[c][SAMPLES / 2], slow_ns[c][0]);

        bocpd_ultra_free(&fast[c]);
        bocpd_naive_free(&slow[c]);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "accuracy") == 0)
        return run_accuracy();

    if (argc >= 2 && strcmp(argv[1], "repeat") == 0)
        return run_repeat();

    if (argc >= 2 && strcmp(argv[1], "speed") == 0)
        return run_speed(argc >= 3 ? atoi(argv[2]) : -1,
                         argc >= 4 ? argv[3] : "one core");

    fprintf(stderr, "usage: figures accuracy | figures repeat | figures speed [cpu] [label]\n");
    return 2;
}
