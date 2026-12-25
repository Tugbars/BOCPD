# BOCPD 

**Bayesian online changepoint detection in C, with an AVX2 kernel that costs about one nanosecond per run length per observation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C Standard](https://img.shields.io/badge/C-C11-green.svg)](https://en.wikipedia.org/wiki/C11_(C_standard_revision))
[![SIMD](https://img.shields.io/badge/SIMD-AVX2-orange.svg)](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)

## What changepoint detection is for

A stream of measurements often behaves one way for a while and then, abruptly, another. A sensor starts reading high after a fault. A service's latency steps up after a release. A market goes from calm to volatile. A changepoint detector finds the moments where that happens, and an online one finds them while the data is still arriving, one observation at a time.

Bayesian online changepoint detection (BOCPD, [Adams & MacKay 2007](https://arxiv.org/abs/0710.3742)) does not answer with a yes or a no. After each observation it gives a probability for every possible *run length*, the number of observations since the last change. While nothing changes, the probability sits on a run that grows by one each step. When something does, it moves to a short run. From that distribution you can read where the last change probably was, how long the current regime has lasted, and how sure the detector is of both.

Each run is modelled here as normally distributed data whose mean and variance are both unknown. The detector therefore responds to a shift in level, to a change in spread, and to both at once.

## Aim of this repository

The method is simple and costly. It carries one hypothesis for every run length that is still plausible and rescores all of them on every observation. Tracking 1,000 run lengths means 1,000 probability calculations per data point, and a direct implementation spends about 35 ns on each.

This repository exists to make that cheap enough to run on thousands of fast streams at once, such as one detector per traded instrument, while still computing the whole distribution:

- **The whole distribution is kept.** Every run length up to the maximum you choose is tracked, in double precision. Nothing is pruned down to the few best candidates. The only run lengths dropped are the longest ones, once their probability falls below one in a million. Of the runs that outlast the maximum, the two most probable are carried on, so a long quiet stretch is not taken for a change.
- **About 1 ns per run length.** A step that tracks 256 run lengths takes 0.29 µs on one core of a desktop processor.
- **Many detectors at once.** A pool puts thousands of detectors in one allocation and lets them share their lookup tables.

The speed comes from an identity between the prediction and the update of each hypothesis. It lets a single pass do both, with one logarithm and one exponential per run length. The derivation is at the top of [src/bocpd_ultra_opt_asm.c](src/bocpd_ultra_opt_asm.c).

The library is one C11 source file and one header. It needs an x86-64 processor with AVX2 and FMA.

## Accuracy

The figure follows one series of 1,600 observations through the detector. The series changes five times, at known places and in known ways, so every output can be compared with the truth.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/accuracy-dark.png">
  <img src="docs/accuracy-light.png" width="880" alt="Four stacked charts over 1,600 observations: the data with its five changes marked, the true run length against the most likely run length reported by the library, the p_changepoint output, and the difference between the library's distribution and the exact one.">
</picture>

**Observations.** The data, with the mean it was drawn around and two standard deviations either side. The vertical lines mark the changes. The mean moves by three standard deviations twice and by one standard deviation once, the spread triples, and the spread falls to a sixth.

**Run length.** The true run length is a sawtooth: it climbs by one per observation and falls back at each change. The blue line is the run length the library considers most likely, `map_runlength`, and it follows the sawtooth. After each change it takes between 1 and 11 observations to drop. The slowest is the shift of one standard deviation at 850, which it also dates 4 observations late, so the blue line runs just under the true one until the next change.

**`p_changepoint`.** The probability that the current run is at most four observations long. It spikes when a change is plain within a few observations of happening. It barely moves at 1,100, where the spread shrinks. No single observation is surprising there, and by the time the detector is convinced, the new run is already longer than four. It starts at 1 because at the start of a series every run is short.

**Difference from the exact distribution.** How far the reported distribution is from the right one: the absolute difference in probability, summed over all run lengths. The exact distribution comes from a separate implementation, in [docs/figures.c](docs/figures.c), that keeps every run length and uses no fast arithmetic. The blue line is the library. The grey line is its arithmetic alone, measured against a textbook implementation that drops the same run lengths. Where the two lines part, the difference comes from dropping run lengths. One that is dropped at one in a million cannot come back, even when later observations would have given it some weight again.

One series is an anecdote, so the same series was drawn 200 times with different noise. The figure shows the first. All 1,000 changes were detected.

| Change | Observations until detected | Error in its location | `p_changepoint` passed 0.5 |
| --- | --- | --- | --- |
| Mean +3σ, at 300 | 2 (4) | 0 (1) | 173 of 200 |
| Spread ×3, at 550 | 4 (10) | 1 (5) | 162 of 200 |
| Mean −1σ, at 850 | 16 (34) | 1 (8) | 27 of 200 |
| Spread ÷6, at 1,100 | 5 (6) | 0 (1) | 0 of 200 |
| Mean +3σ, at 1,350 | 2 (4) | 0 (1) | 166 of 200 |

The middle columns give the median, with the 90th percentile in brackets. A change counts as detected once the most likely run starts within 20 observations of it for 10 observations in a row. The error is how far from the change that start sits for most of the run, in observations.

- **Every change was found, most of them fast.** Four of the five kinds are detected within 10 observations nine times in ten. The shift of one standard deviation takes a median of 16. Where a change is placed is right to within one observation for three of the kinds, and to within 5 and 8 for the other two, again nine times in ten.
- **`p_changepoint` only reports abrupt changes.** It never passed 0.5 when the spread fell, and passed it for 27 of 200 shifts of one standard deviation. The series in the figure is one of the 27. Watch `map_runlength` to catch the rest.
- **There are false alarms.** Once a run is 60 observations old, the most likely run still sometimes moves to a different start for a while. The median is two such episodes per series of 1,600 observations, and one series in ten has seven or more.
- **The fast arithmetic does not change the answer.** At all 320,000 steps the library's most likely run length was the exact distribution's. Its arithmetic never moved the distribution by more than 1.5 × 10⁻⁶ in total.
- **Dropping run lengths costs more than the arithmetic.** In the median series the worst step differs from the exact distribution by 1.3 × 10⁻⁴ in total, and the worst step of all 200 series by 1.5 × 10⁻².

## Performance

The figure shows how long one call to `bocpd_ultra_step()` takes when every run length the detector may track is alive. That is the most a given `max_run_length` can cost.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/performance-dark.png">
  <img src="docs/performance-light.png" width="880" alt="Time per observation against the number of run lengths tracked, from 32 to 4,096, on logarithmic axes. This library rises from 53 ns to 4.2 µs. The textbook implementation rises from 1.3 µs to 122 µs, about 30 times higher throughout.">
</picture>

The cost is proportional to the number of run lengths: 1.6 ns for each at 32, falling to 1.0 ns at 4,096. The grey line is the textbook implementation in [test/test_naiveBench.c](test/test_naiveBench.c). It is the same recursion written directly, with `lgamma`, `log` and `exp` from the C library for every run length, built with the same compiler and flags. The library is 26 to 32 times faster.

| Run lengths tracked | This library | Observations per second | Textbook implementation | Ratio |
| --- | --- | --- | --- | --- |
| 32 | 53 ns | 19.0 million | 1.3 µs | 26× |
| 64 | 88 ns | 11.4 million | 2.4 µs | 27× |
| 128 | 155 ns | 6.5 million | 4.5 µs | 29× |
| 256 | 292 ns | 3.4 million | 8.8 µs | 30× |
| 512 | 555 ns | 1.8 million | 17 µs | 31× |
| 1,024 | 1.1 µs | 0.93 million | 34 µs | 32× |
| 2,048 | 2.1 µs | 0.47 million | 68 µs | 32× |
| 4,096 | 4.2 µs | 0.24 million | 122 µs | 29× |

Measured on an Intel Core i9-14900KF, pinned to one performance core, with GCC 15.2 and the flags in [test/CMakeLists.txt](test/CMakeLists.txt) (`-O3 -march=native`). Each number is the median of 21 timings.

Two things move these numbers:

- **The data.** The cost follows the run lengths that are alive, not the maximum. After a change the old ones die off, so a series with changes in it costs less. The series in the accuracy figure allowed 1,024 run lengths and kept 154 alive on average.
- **The compiler.** With MSVC 19.42 and the flags in `test/CMakeLists.txt`, a step takes about 5% longer at 4,096 run lengths and about 30% longer at 32.

The figures and tables in these two sections are generated by [docs/figures.c](docs/figures.c) and [docs/figures.py](docs/figures.py), from the data files beside them.

## On market data

The series in the accuracy figure was made up so that its changes would be known. This one is real: 3,400 daily bars of Bitcoin against the dollar from Binance, August 2017 to December 2026. There is no truth to compare with, so the check is a different one. The same values in random order have nothing in them to find, and a detector that finds changes there is inventing them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="test/binance/results/btcusdt-1d-realized-range-dark.png">
  <img src="test/binance/results/btcusdt-1d-realized-range-light.png" width="880" alt="Four stacked charts over Bitcoin's daily bars from 2017 to 2026: the price with the 62 changes the detector found marked, each day's volatility with its level in each run, the run length reported at the time, and the p_changepoint output.">
</picture>

**What the detector is given.** Neither the price nor its returns. A run is modelled as normally distributed data, and daily returns have tails far too heavy for that, so a single large return would read as a change. The detector is given the logarithm of each day's volatility instead, which is close to normal. The volatility is measured from the high–low ranges of the 24 hourly bars inside the day. What the detector finds are therefore changes in how much the price moves, not in which direction.

**Volatility.** Each day's reading in grey and, in blue, its level in each run. The vertical lines are the changes: the starts of the runs the detector still believes in at the end of the series. It was told to expect a change every 250 days.

**Run length and `p_changepoint`.** Both as they were reported on the day. The run length therefore also shows the changes the detector announced and then took back.

- **62 changes, and none in shuffled data.** Five shuffles of the same 3,400 values gave no change at all.
- **Large changes are seen at once.** In the crash of 12 March 2020 the volatility went from 2.6% a day to 29%, and on 8 November 2022, as the FTX exchange failed, from 1.9% to 7.9%. Both were reported at the close of their first day. The 26 changes that at least doubled or halved the volatility took a median of 2 days.
- **Small changes take a week or more.** The other 36 took a median of 9 days, and the median over all 62 is 6. A change counts as seen once the most likely run starts within 10 days of where the detector finally placed it.
- **The reading matters.** A day's own high–low range is one measurement of its volatility, where 24 hourly ranges are 24. Given that instead, the same detector finds 34 changes and takes a median of 10 days.
- **What is not live.** The list of changes is read back at the end of the series. `beta0` was chosen by a grid over the whole of it, and `mu0` is the mean of the first 200 days.

The figure and the list of changes in [test/binance/results/](test/binance/results/) are written by [test/binance/pipeline.py](test/binance/pipeline.py), which downloads the bars itself. It also takes other pairs, 4-hour and hourly bars, and three other volatility readings. It needs numpy, pandas and matplotlib.

```sh
cmake -S . -B build
cmake --build build --config Release
python test/binance/pipeline.py
```

## How to use

Add [src/bocpd_ultra_opt_asm.c](src/bocpd_ultra_opt_asm.c) to your build and put [include/](include/) on the include path, with AVX2 and FMA enabled:

- GCC: `-O3 -mavx2 -mfma -Iinclude`, and link with `-lm`.
- MSVC: `/O2 /arch:AVX2 /Iinclude`.
- MinGW GCC before 16: also `-Wa,-muse-unaligned-vector-move`, on every file that includes the header.

```c
#include <stdio.h>
#include "bocpd_asm.h"

/* Reports where each run began, as the detector works it out */
int watch(const double *data, size_t n)
{
    /* What a run looks like before any data: mean near 0, variance near 1 */
    bocpd_prior_t prior = {.mu0 = 0.0, .kappa0 = 1.0, .alpha0 = 1.0, .beta0 = 1.0};
    bocpd_asm_t detector;

    /* A change is expected every 250 observations or so. Each run length up
     * to 1,024 gets a hypothesis of its own */
    if (bocpd_ultra_init(&detector, 250.0, prior, 1024) != 0)
        return -1;

    size_t run_start = 0;

    for (size_t i = 0; i < n; i++)
    {
        bocpd_ultra_step(&detector, data[i]);

        /* Index of the first observation of the run the detector believes it is in */
        size_t start = detector.t - detector.map_runlength;

        if (start != run_start)
            printf("after %zu observations: the current run began at %zu\n",
                   detector.t, start);
        run_start = start;
    }

    bocpd_ultra_free(&detector);
    return 0;
}
```

Given the series from the accuracy figure, whose changes are at 300, 550, 850, 1,100 and 1,350, it prints:

```text
after 302 observations: the current run began at 300
after 551 observations: the current run began at 550
after 861 observations: the current run began at 858
after 917 observations: the current run began at 854
after 1103 observations: the current run began at 1094
after 1110 observations: the current run began at 1099
after 1353 observations: the current run began at 1350
```

The detector revises its answer as evidence arrives, which is why two of the changes are reported twice.

After each step the detector holds:

| Output | Meaning |
| --- | --- |
| `map_runlength` | The most likely number of observations in the current run. `t - map_runlength` is the index of its first observation. It is not limited by `max_run_length`. |
| `p_changepoint` | The probability that the run is at most four observations long. It reports abrupt changes only. |
| `bocpd_ultra_get_posterior()` | The whole distribution: the probability of each run length. It has at most `max_run_length` entries, and when all are in use the last one covers every longer run. |
| `predictive` | The probability density the detector gave the latest observation before seeing it. A grid uses it to score its detectors. |

The three arguments that matter:

- **`hazard_lambda`** is how many observations you expect between changes. Smaller values make the detector quicker to declare one, and more prone to false alarms.
- **`prior`** is what a run looks like before it has any data. `mu0` is its expected mean and `kappa0` is how many observations that guess is worth. `beta0 / alpha0` is roughly its expected variance, so scale `beta0` to your data. It is the value that matters most: far too large and the detector can miss every change, far too small and it sees them late.
- **`max_run_length`** is how many run lengths get a hypothesis of their own, rounded up to a multiple of 8. Each takes 72 bytes, or 40 in a pool. Runs that last longer are still followed, but only the two most probable of them, each with its true length and statistics. In practice those are the old run and the strongest newer one. So `map_runlength` goes on counting past the limit, and a change too faint to show within the limit can still win later. What a small value gives up is every other candidate older than that, and with them some of the faintest changes. What a large value costs is time, about 1 ns per run length per observation.

A NaN or an infinity restarts the detector, so filter out missing values first unless a gap should count as a change.

For many streams with the same settings, a pool allocates all the detectors at once:

```c
bocpd_pool_t pool;

if (bocpd_pool_init(&pool, 10000, 250.0, prior, 256) != 0)
    return 1;

bocpd_ultra_step(bocpd_pool_get(&pool, 42), x);   /* stream 42 saw x */

bocpd_pool_free(&pool);
```

Detectors are independent of each other, so separate threads can step separate detectors. One detector must not be stepped from two threads at once.

If you do not know the scale of your data in advance, a grid chooses `beta0` for you. It runs several detectors that differ only in `beta0`, scores each by how well it predicted every observation before seeing it, and points at the best one:

```c
bocpd_grid_t grid;

/* Nine values of beta0, a factor of 10 apart, with prior.beta0 in the middle */
if (bocpd_grid_init(&grid, 9, 10.0, 250.0, prior, 1024) != 0)
    return 1;

bocpd_grid_step(&grid, x);

/* Read the outputs from the detector that has predicted the stream best so far */
printf("run length %zu\n", bocpd_grid_best(&grid)->map_runlength);

bocpd_grid_free(&grid);
```

A grid of n detectors takes n times as long per observation as one. Every observation counts equally towards the scores, however old, so the choice settles early and is slow to move if the scale of a stream drifts later. A grid can only choose among its own values.

To build and run the tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release
```

### Upgrading from V3

- `detector.r` is gone. Read the distribution with `bocpd_ultra_get_posterior()`.
- The interleaved-layout macros (`BOCPD_IBLK_*`, `BOCPD_CUR_BUF`) are gone.
- Run length k now means exactly k observations, so `map_runlength` reads one higher than before on a run from the start.
- `active_len` is 1 before the first observation, not 0.
- A run longer than `max_run_length` is no longer dropped. `map_runlength` goes on counting, so it can exceed `max_run_length`. Do not use it as an index without checking it against the number of entries `bocpd_ultra_get_posterior()` returned.
- `bocpd_ultra_init()` and `bocpd_pool_init()` reject a non-positive `kappa0`, `alpha0` or `beta0`.
- The library needs libm.

## References

1. Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection. [arXiv:0710.3742](https://arxiv.org/abs/0710.3742).
2. Murphy, K. P. (2007). [Conjugate Bayesian analysis of the Gaussian distribution](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf).

## License

MIT. See [LICENSE](LICENSE).
