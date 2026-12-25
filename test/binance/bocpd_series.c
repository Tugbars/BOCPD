/**
 * @file bocpd_series.c
 * @brief Runs the detector over a series and prints what it reports each step.
 *
 *     bocpd_series LAMBDA CAPACITY MU0 KAPPA0 ALPHA0 BETA0 [GRID_N GRID_RATIO] < series > steps.csv
 *     bocpd_series --self-test
 *
 * The series comes from standard input, one observation per line. The output is
 * a few "# key: value" lines and then a CSV with one row per observation:
 *
 *     t,map_runlength,p_changepoint,predictive,active_len
 *
 * With GRID_N and GRID_RATIO, a grid of GRID_N detectors first chooses beta0:
 * BETA0 is then the middle of the grid, neighbours differ by the factor
 * GRID_RATIO, and the value whose detector predicted the series best is the one
 * the reported run uses. It is printed as "# beta0".
 *
 * This is the bridge between the library and pipeline.py, which prepares the
 * series from Binance bars and reads the changes out of the CSV.
 *
 * --self-test runs a built-in series with one change through the same code and
 * fails unless the detector ends up counting from that change. CTest runs it.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bocpd_asm.h"

/** @brief Reads every number on standard input. Returns NULL, having said why,
 *         if a line is not a number or memory runs out. */
static double *read_series(size_t *n_out)
{
    size_t n = 0, room = 4096;
    double *x = malloc(room * sizeof *x);
    char line[256];

    while (x && fgets(line, sizeof line, stdin)) {
        char *end;
        const double v = strtod(line, &end);
        if (end == line) {
            /* Nothing but white space is an empty line; anything else is an error */
            while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')
                end++;
            if (*end == '\0')
                continue;
            fprintf(stderr, "bocpd_series: not a number: %s", line);
            free(x);
            return NULL;
        }
        if (n == room) {
            double *bigger = realloc(x, 2 * room * sizeof *x);
            if (!bigger) {
                fprintf(stderr, "bocpd_series: out of memory\n");
                free(x);
                return NULL;
            }
            x = bigger;
            room *= 2;
        }
        x[n++] = v;
    }
    if (!x)
        fprintf(stderr, "bocpd_series: out of memory\n");
    *n_out = n;
    return x;
}

/**
 * @brief Runs the detector over x and prints the report.
 *
 * @param grid_n    Detectors in the grid that chooses beta0, or 0 for no grid
 * @param last_map  Receives map_runlength after the last observation
 *
 * @return 0, or 1 if the settings were rejected or memory ran out
 */
static int report(const double *x, size_t n, double lambda, size_t capacity,
                  bocpd_prior_t prior, size_t grid_n, double grid_ratio, size_t *last_map)
{
    /* The grid sees the whole series before the reported run starts, so the
     * beta0 it chooses is the one number here that has seen the future */
    if (grid_n > 0) {
        bocpd_grid_t grid;
        if (bocpd_grid_init(&grid, grid_n, grid_ratio, lambda, prior, capacity) != 0) {
            fprintf(stderr, "bocpd_series: the grid rejected its settings\n");
            return 1;
        }
        for (size_t i = 0; i < n; i++)
            bocpd_grid_step(&grid, x[i]);
        prior.beta0 = bocpd_grid_best(&grid)->prior.beta0;
        bocpd_grid_free(&grid);
    }

    bocpd_asm_t b;
    if (bocpd_ultra_init(&b, lambda, prior, capacity) != 0) {
        fprintf(stderr, "bocpd_series: the detector rejected its settings\n");
        return 1;
    }

    size_t *map = malloc(n * sizeof *map);
    size_t *active = malloc(n * sizeof *active);
    double *p = malloc(n * sizeof *p);
    double *predictive = malloc(n * sizeof *predictive);
    int status = 1;

    if (map && active && p && predictive) {
        double log_likelihood = 0.0, active_sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            bocpd_ultra_step(&b, x[i]);
            map[i] = b.map_runlength;
            p[i] = b.p_changepoint;
            predictive[i] = b.predictive;
            active[i] = b.active_len;
            log_likelihood += log(b.predictive);
            active_sum += (double)b.active_len;
        }

        printf("# observations: %zu\n", n);
        printf("# hazard_lambda: %.17g\n", lambda);
        printf("# max_run_length: %zu\n", b.capacity);
        printf("# beta0: %.17g\n", prior.beta0);
        printf("# log_likelihood: %.6f\n", log_likelihood);
        printf("# mean_active_len: %.2f\n", active_sum / (double)n);
        printf("t,map_runlength,p_changepoint,predictive,active_len\n");
        for (size_t i = 0; i < n; i++)
            printf("%zu,%zu,%.9g,%.17g,%zu\n", i, map[i], p[i], predictive[i], active[i]);
        *last_map = map[n - 1];
        status = 0;
    } else {
        fprintf(stderr, "bocpd_series: out of memory\n");
    }

    free(map);
    free(active);
    free(p);
    free(predictive);
    bocpd_ultra_free(&b);
    return status;
}

/**
 * @brief 300 observations around 0, then 300 around 3, with scatter near 0.6.
 *
 * The run length reported at the end must be the 300 since the change, give or
 * take a few. The grid has to find beta0 from a middle value 1,000 times too
 * large.
 */
static int self_test(void)
{
    enum { N = 600, CHANGE = 300 };
    double x[N];
    unsigned long long state = 20261225ULL;

    for (int i = 0; i < N; i++) {
        double sum = 0.0;
        for (int k = 0; k < 4; k++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            sum += (double)(state >> 11) * (1.0 / 9007199254740992.0);
        }
        x[i] = (sum - 2.0) + (i < CHANGE ? 0.0 : 3.0);
    }

    const bocpd_prior_t prior = {0.0, 0.1, 1.0, 300.0};
    size_t last_map = 0;
    if (report(x, N, 250.0, 1024, prior, 9, sqrt(10.0), &last_map) != 0)
        return 1;
    if (last_map + 5 < N - CHANGE || last_map > N - CHANGE + 5) {
        fprintf(stderr, "bocpd_series: self-test FAILED, run length %zu at the end, "
                        "expected about %d\n", last_map, N - CHANGE);
        return 1;
    }
    fprintf(stderr, "bocpd_series: self-test passed, run length %zu at the end\n", last_map);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0)
        return self_test();
    if (argc != 7 && argc != 9) {
        fprintf(stderr, "usage: bocpd_series LAMBDA CAPACITY MU0 KAPPA0 ALPHA0 BETA0 "
                        "[GRID_N GRID_RATIO] < series > steps.csv\n"
                        "       bocpd_series --self-test\n");
        return 2;
    }
    const double lambda = strtod(argv[1], NULL);
    const size_t capacity = (size_t)strtoul(argv[2], NULL, 10);
    bocpd_prior_t prior;
    prior.mu0 = strtod(argv[3], NULL);
    prior.kappa0 = strtod(argv[4], NULL);
    prior.alpha0 = strtod(argv[5], NULL);
    prior.beta0 = strtod(argv[6], NULL);
    const size_t grid_n = argc == 9 ? (size_t)strtoul(argv[7], NULL, 10) : 0;
    const double grid_ratio = argc == 9 ? strtod(argv[8], NULL) : 0.0;
    if (argc == 9 && grid_n == 0) {
        fprintf(stderr, "bocpd_series: GRID_N must be at least 1\n");
        return 2;
    }

    size_t n = 0;
    double *x = read_series(&n);
    if (!x)
        return 1;
    if (n == 0) {
        fprintf(stderr, "bocpd_series: no series on standard input\n");
        free(x);
        return 1;
    }

    size_t last_map = 0;
    const int status = report(x, n, lambda, capacity, prior, grid_n, grid_ratio, &last_map);
    free(x);
    return status;
}
