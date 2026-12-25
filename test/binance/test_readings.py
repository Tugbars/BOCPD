"""Checks readings.py on a simulated price whose volatility is known.

    python test/binance/test_readings.py

The price moves in ten-second steps for 400 days: 2% a day for the first 200,
then 5% a day. Needs no download and no build. Exits with an error if a check
fails.
"""
import numpy as np
import pandas as pd

from readings import (DAY_MS, HOUR_MS, coarsen, inside, log_garman_klass, log_range,
                      log_realized, log_realized_range, remove_weekly_shape)

DAYS, STEP_MS = 400, 10_000
PER_DAY = DAY_MS // STEP_MS
LOW, HIGH = 2.0, 5.0                    # percent a day
FIRST_MS = 18_500 * DAY_MS              # a midnight, UTC


def simulate():
    rng = np.random.default_rng(3)
    sigma = np.repeat(np.where(np.arange(DAYS) < DAYS // 2, LOW, HIGH), PER_DAY) / 100.0
    price = 30000.0 * np.exp(np.cumsum(rng.standard_normal(DAYS * PER_DAY)
                                       * sigma / np.sqrt(PER_DAY)))
    tick = pd.DataFrame({"open_time_ms": FIRST_MS + np.arange(DAYS * PER_DAY) * STEP_MS})
    tick["open"] = np.concatenate(([30000.0], price[:-1]))
    tick["close"] = price
    tick["high"] = np.maximum(tick["open"], tick["close"])
    tick["low"] = np.minimum(tick["open"], tick["close"])
    return tick


def check(ok, message):
    if not ok:
        raise SystemExit("FAIL: " + message)


def by_hand():
    """The realized readings on eight finer bars small enough to work out by hand:
    two coarse bars of four, with one jump between finer bars in the first."""
    up = np.log(1.1)
    finer = pd.DataFrame({
        "open_time_ms": np.arange(8) * HOUR_MS,
        "open":  [100.0, 100.0, 110.0, 110.0, 121.0, 121.0, 121.0, 121.0],
        "high":  [100.0, 100.0, 110.0, 121.0, 133.1, 133.1, 133.1, 133.1],
        "low":   [100.0, 100.0, 110.0, 110.0, 121.0, 133.1, 133.1, 133.1],
        "close": [100.0, 100.0, 110.0, 121.0, 133.1, 133.1, 133.1, 133.1],
    })
    finer.loc[5:, "open"] = 133.1
    coarse = coarsen(finer, 4 * HOUR_MS)
    check(len(coarse) == 2, "coarsen() did not make two bars of eight")

    # Bar 0: a jump of 10% between its second and third finer bars, then a finer
    # bar that ranges over 10%. Bar 1: one finer bar that ranges over 10%.
    ranged = up * up / (4.0 * np.log(2.0))
    want = np.log(100.0 * np.sqrt([up * up + ranged, ranged]))
    got = log_realized_range(finer, coarse)
    check(np.allclose(got, want, rtol=0, atol=1e-12),
          "realized range by hand: got %s, want %s" % (got, want))

    # Returns: bar 0 has two moves of 10%, bar 1 has one
    want = np.log(100.0 * np.sqrt([2 * up * up, up * up]))
    got = log_realized(finer, coarse)
    check(np.allclose(got, want, rtol=0, atol=1e-12),
          "realized by hand: got %s, want %s" % (got, want))


def main():
    by_hand()
    tick = simulate()
    day = coarsen(tick, DAY_MS)
    hour = coarsen(tick, HOUR_MS)
    five = coarsen(tick, 300_000)
    check(len(day) == DAYS and len(hour) == 24 * DAYS, "coarsen() lost or invented bars")

    # Each reading recovers the true volatility, and its day-to-day scatter is in
    # the expected order. `allowed` is the reading's known factor from the truth,
    # with room for what 200 days leave to chance, which is most for the readings
    # that scatter most. A range is about 1.67 volatilities wide, and a realized
    # range reads low by a little because the simulated price has only so many
    # steps in a bar.
    half = DAYS // 2
    readings = [
        ("range", log_range(day), (1.50, 1.83)),
        ("garman-klass", log_garman_klass(day), (0.90, 1.10)),
        ("realized, hourly", log_realized(hour, day), (0.95, 1.05)),
        ("realized range, hourly", log_realized_range(hour, day), (0.92, 1.00)),
        ("realized, 5-minute", log_realized(five, day), (0.98, 1.02)),
        ("realized range, 5-minute", log_realized_range(five, day), (0.84, 0.95)),
    ]
    print("%-26s %8s %8s %9s" % ("reading", "2% days", "5% days", "scatter"))
    scatter = {}
    for name, x, allowed in readings:
        v = np.exp(x)
        low = float(np.sqrt((v[:half] ** 2).mean()))
        high = float(np.sqrt((v[half:] ** 2).mean()))
        scatter[name] = float(x[:half].std())
        print("%-26s %7.2f%% %7.2f%% %9.3f" % (name, low, high, scatter[name]))
        check(allowed[0] <= low / LOW <= allowed[1] and allowed[0] <= high / HIGH <= allowed[1],
              "%s reads %.2f%% and %.2f%% where the truth is %g%% and %g%%"
              % (name, low, high, LOW, HIGH))
    order = ["range", "garman-klass", "realized, hourly", "realized range, hourly",
             "realized, 5-minute", "realized range, 5-minute"]
    check(all(scatter[a] > scatter[b] for a, b in zip(order[:-1], order[1:])),
          "the readings are not in the expected order of steadiness")

    # Bars missing, as when the exchange is down: ten hours of day 5, all of day
    # 9, and so day 9's daily bar too. Every remaining hour must still land in its
    # own day, and days that lost no hours must read exactly as before. Day 10
    # opens where day 8 closed, a day's move away, so it must read higher.
    hour_day = (hour["open_time_ms"].to_numpy() - FIRST_MS) // DAY_MS
    hour_of_run = (hour["open_time_ms"].to_numpy() - FIRST_MS) // HOUR_MS
    gone = ((hour_of_run >= 5 * 24 + 6) & (hour_of_run < 5 * 24 + 16)) | (hour_day == 9)
    hour_gaps = hour[~gone].reset_index(drop=True)
    day_gaps = day[day["open_time_ms"] != FIRST_MS + 9 * DAY_MS].reset_index(drop=True)

    which, keep = inside(hour_gaps, day_gaps)
    check(keep.all(), "an hour was left out although its day exists")
    check((day_gaps["open_time_ms"].to_numpy()[which]
           == hour_gaps["open_time_ms"].to_numpy() // DAY_MS * DAY_MS).all(),
          "an hour was assigned to the wrong day")
    which, keep = inside(hour, day_gaps)
    check((~keep).sum() == 24 and (hour_day[~keep] == 9).all(),
          "hours of a missing day were assigned to another day")

    full = log_realized_range(hour, day)
    with_gaps = log_realized_range(hour_gaps, day_gaps)
    kept_days = np.delete(np.arange(DAYS), 9)
    untouched = ~np.isin(kept_days, (5, 10))
    check(np.array_equal(with_gaps[untouched], full[kept_days][untouched]),
          "a gap changed the reading of a day it did not touch")
    check(with_gaps[kept_days == 5][0] != full[5], "losing ten hours left a day's reading as it was")
    check(with_gaps[kept_days == 10][0] > full[10], "the move across a missing day was lost")

    # Removing a weekly pattern: plant one in flat hourly data and get flat data
    # back, without moving the level
    rng = np.random.default_rng(4)
    flat = 0.3 * rng.standard_normal(len(hour))
    slot = (hour["time"].dt.dayofweek * 24 + hour["time"].dt.hour).to_numpy()
    shape = np.where(hour["time"].dt.dayofweek.to_numpy() >= 5, -0.5, 0.2)
    shape = shape - np.array([shape[slot == s].mean() for s in range(168)]).mean()
    cleaned = remove_weekly_shape(hour, flat + 1.7 + shape)
    late = hour_of_run >= 30 * 7 * 24                # once 26 weeks of history exist
    by_slot = pd.Series(cleaned[late]).groupby(slot[late]).mean()
    check(by_slot.std() < 0.08, "a weekly pattern is left: %.3f" % by_slot.std())
    check(abs(cleaned[late].mean() - 1.7) < 0.02,
          "the level moved: %.3f, was 1.7" % cleaned[late].mean())

    # It must not look ahead: what comes later cannot change what came before.
    # The cut is in the middle of a week, where a pattern taken from the current
    # week would show.
    cut = 40 * 7 * 24 + 60
    later = flat + 1.7 + shape
    later[cut:] += 5.0
    check(np.array_equal(remove_weekly_shape(hour, later)[:cut], cleaned[:cut]),
          "removing the weekly pattern looked ahead")

    print("All checks passed")


if __name__ == "__main__":
    main()
