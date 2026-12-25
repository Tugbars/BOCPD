"""Volatility readings: one number per bar for the detector to follow.

Every reading is the natural logarithm of a volatility in percent. The logarithm
matters: the library assumes normal data within a run, and the logarithm of a
volatility is close to normal where returns themselves are not.

    log_range           the bar's own high-low range
    log_garman_klass    the bar's own open, high, low and close
    log_realized        the returns of the finer bars inside the bar
    log_realized_range  the high-low ranges of the finer bars inside the bar

The last is the steadiest and the one pipeline.py uses by default. Needs numpy
and pandas. test_readings.py checks all four on a simulated price.
"""
import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def bars(path):
    """Bars as fetch.py wrote them, with a `time` column added."""
    b = pd.read_csv(path)
    b["time"] = pd.to_datetime(b["open_time_ms"], unit="ms")
    return b


def coarsen(b, step_ms):
    """Bars of `step_ms` built from finer bars. A period with no finer bars gets
    no bar."""
    key = b["open_time_ms"].to_numpy() // step_ms
    g = b.groupby(key)
    out = pd.DataFrame({"open_time_ms": g["open_time_ms"].first().to_numpy() // step_ms * step_ms,
                        "open": g["open"].first().to_numpy(), "high": g["high"].max().to_numpy(),
                        "low": g["low"].min().to_numpy(), "close": g["close"].last().to_numpy()})
    out["time"] = pd.to_datetime(out["open_time_ms"], unit="ms")
    return out


def inside(finer, coarse):
    """For each finer bar, the index of the coarse bar that contains it, and
    whether there is one.

    Goes by time and not by position, because either series can have gaps where
    the exchange was down. Counting positions would shift every bar after a gap."""
    start = coarse["open_time_ms"].to_numpy()
    step = int(np.diff(start).min())
    t = finer["open_time_ms"].to_numpy()
    which = np.searchsorted(start, t, side="right") - 1
    keep = (which >= 0) & (t - start[np.maximum(which, 0)] < step)
    return which, keep


def _positive(v):
    """v with anything not above zero replaced by the smallest positive value, so
    that its logarithm is finite. A bar with no movement at all is rare."""
    if not (v > 0).any():
        raise ValueError("no bar has any movement")
    return np.where(v > 0, v, v[v > 0].min())


def log_range(b):
    """ln of the bar's high-low range in percent."""
    return np.log(_positive(100.0 * np.log(b["high"].to_numpy() / b["low"].to_numpy())))


def log_garman_klass(b):
    """ln of the bar's Garman-Klass volatility in percent."""
    hl = np.log(b["high"].to_numpy() / b["low"].to_numpy())
    co = np.log(b["close"].to_numpy() / b["open"].to_numpy())
    variance = 0.5 * hl * hl - (2.0 * np.log(2.0) - 1.0) * co * co
    return np.log(100.0 * np.sqrt(_positive(variance)))


def _summed(piece, finer, coarse):
    """ln of 100 x the square root of `piece` summed over the finer bars inside
    each coarse bar. A coarse bar with no finer bars falls back on Garman-Klass."""
    which, keep = inside(finer, coarse)
    total = np.bincount(which[keep], weights=piece[keep], minlength=len(coarse))
    out = log_garman_klass(coarse)
    have = total > 0
    out[have] = np.log(100.0 * np.sqrt(total[have]))
    return out


def log_realized(finer, coarse):
    """ln of each coarse bar's realized volatility in percent: the square root of
    the sum of the squared returns of the finer bars inside it."""
    close = finer["close"].to_numpy()
    r = np.diff(np.log(np.concatenate(([finer["open"].iloc[0]], close))))
    return _summed(r * r, finer, coarse)


def log_realized_range(finer, coarse):
    """ln of each coarse bar's volatility in percent, from the high-low ranges of
    the finer bars inside it.

    A range holds more than a return does: it has seen every price in the bar
    and not only the last. Squared and divided by 4 ln 2, it estimates the same
    variance as a squared return, about five times as precisely. Any jump
    between one finer bar's close and the next one's open is added, since no
    range covers it.

    Prices are sampled, so the true high and low are missed by a little and the
    result reads slightly low, by the same factor everywhere. A constant factor
    is a constant offset in the logarithm, which does not move a changepoint."""
    hl = np.log(finer["high"].to_numpy() / finer["low"].to_numpy())
    piece = hl * hl / (4.0 * np.log(2.0))
    jump = np.log(finer["open"].to_numpy()[1:] / finer["close"].to_numpy()[:-1])
    piece[1:] += jump * jump
    return _summed(piece, finer, coarse)


def remove_weekly_shape(b, x, weeks=26):
    """x with its hour-of-week pattern subtracted.

    Bars shorter than a day follow the week: quiet at weekends, busy when the
    American market is open. Left in, that rhythm is most of what the detector
    reports. The pattern is learned from the previous `weeks` weeks only, so
    nothing here looks ahead, and only its shape is removed: the average level
    of those weeks stays in, and with it every change worth detecting. The
    first four weeks have too little history and are left as they are."""
    step = int(np.diff(b["open_time_ms"].to_numpy()).min())
    slot = ((b["time"].dt.dayofweek * 24 + b["time"].dt.hour).to_numpy() * HOUR_MS
            + b["time"].dt.minute.to_numpy() * 60_000) // step
    # 1 Jan 1970 was a Thursday; four days later a week begins
    week = ((b["open_time_ms"].to_numpy() - 4 * DAY_MS) // (7 * DAY_MS)).astype(np.int64)
    table = pd.DataFrame({"x": x, "slot": slot, "week": week}).pivot_table(
        index="week", columns="slot", values="x")
    table = table.reindex(index=range(table.index.min(), table.index.max() + 1),
                          columns=range(7 * DAY_MS // step))
    past = table.shift(1).rolling(weeks, min_periods=4).mean()
    shape = past.sub(past.mean(axis=1), axis=0).fillna(0.0)
    return x - shape.to_numpy()[week - table.index.min(), slot]
