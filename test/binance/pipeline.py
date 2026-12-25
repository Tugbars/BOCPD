"""Finds changes in the volatility of a Binance market with the BOCPD library.

    bars  ->  one volatility reading per bar  ->  the library  ->  changes, delays, figure

Build the project first, so that the bocpd_series program exists, then run:

    cmake -S . -B build
    cmake --build build --config Release
    python test/binance/pipeline.py

Options (python test/binance/pipeline.py --help):

    --bar      1d (default), 4h or 1h
    --reading  realized-range (default), realized, garman-klass or range: see readings.py
    --finer    the bars inside each bar that the realized readings are built from:
               1h or 5m. By default 1h for daily bars and 5m for shorter ones
    --symbol   BTCUSDT (default) or any other Binance spot pair
    --start, --end   the period, as YYYY-MM-DD in UTC; the end day is not included

Bars are downloaded once into data/, which git ignores. Five-minute bars for the
whole default period are about a thousand requests and take a while.

Writes, into results/:

    changes-SYMBOL-BAR-READING.csv        one line per change the detector settled on
    SYMBOL-BAR-READING-{light,dark}.png   the figure

and prints how the reading compares with `range`, the plainest one, on the same
bars. Needs numpy, pandas and matplotlib.

WHAT THE NUMBERS MEAN

A change is one the detector still believes in at the end of the series: its
most likely run at the last bar, then its most likely run just before that one
began, and so on back. While the series was arriving it also raised alerts it
later withdrew; those are not counted.

The delay of a change is the number of bars from the change until the
detector's most likely run first began within TOL bars of it.

"Shuffled" is the number of changes found in the same values in random order.
Nothing is there to find, so anything found is a false alarm.

Sub-daily bars have the weekly pattern removed before detection, and the
expected run length is EXPECTED_RUN_DAYS whatever the bar.

Two settings are not what a live detector would have had on its first day: mu0
is the mean of the first 200 days of readings, and beta0 is chosen by the
library's grid over the whole series.
"""
import argparse
import datetime
import io
import os
import pathlib
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from readings import (DAY_MS, bars, log_garman_klass, log_range, log_realized,
                      log_realized_range, remove_weekly_shape)

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA, RESULTS = HERE / "data", HERE / "results"

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

EXPECTED_RUN_DAYS = 250         # hazard_lambda, in days whatever the bar
KAPPA0, ALPHA0 = 0.1, 1.0       # weak prior; mu0 is the mean of the first 200 days
GRID = (13, 10 ** 0.5)          # beta0: 13 values a factor of sqrt(10) apart, around 1
SHUFFLES = 5                    # shuffled copies for the control (2 for sub-daily bars)
TOL = 10                        # bars: how near a change an alert must point to count

BAR_MS = {"1d": DAY_MS, "4h": DAY_MS // 6, "1h": DAY_MS // 24, "5m": DAY_MS // 288}
FINER = {"1d": "1h", "4h": "5m", "1h": "5m"}
UNIT = {"1d": "day", "4h": "4-hour bar", "1h": "hour"}
FINER_NAME = {"1h": "hourly", "5m": "5-minute"}
NAMES = {"BTCUSDT": "Bitcoin", "ETHUSDT": "Ether"}
PANEL = {
    "realized-range": "Volatility of each %(unit)s, from the ranges of the %(finer)s bars inside it",
    "realized": "Volatility of each %(unit)s, from the returns of the %(finer)s bars inside it",
    "garman-klass": "Volatility of each %(unit)s, from its open, high, low and close",
    "range": "Range of each %(unit)s, high to low",
}


# ----------------------------------------------------------------------------
# Bars and readings
# ----------------------------------------------------------------------------

def load(symbol, interval, start, end):
    """Bars from Binance for [start, end), downloaded once."""
    path = DATA / ("%s-%s-%s-%s.csv" % (symbol.lower(), interval, start.strftime("%Y%m%d"),
                                         end.strftime("%Y%m%d")))
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print("downloading %s %s bars ..." % (symbol, interval), flush=True)
        subprocess.run([sys.executable, "-I", str(HERE / "fetch.py"), symbol, interval,
                        str(int(start.timestamp() * 1000)), str(int(end.timestamp() * 1000)),
                        str(path)], check=True)
    return bars(path)


def reading(kind, b, finer):
    """One number per bar: the logarithm of a volatility in percent. Returns what
    the detector is given, and the same before the weekly pattern is removed,
    which is what the figure shows."""
    if kind == "range":
        raw = log_range(b)
    elif kind == "garman-klass":
        raw = log_garman_klass(b)
    elif kind == "realized":
        raw = log_realized(finer, b)
    else:
        raw = log_realized_range(finer, b)
    daily = int(np.diff(b["open_time_ms"].to_numpy()).min()) == DAY_MS
    return (raw if daily else remove_weekly_shape(b, raw)), raw


# ----------------------------------------------------------------------------
# The detector
# ----------------------------------------------------------------------------

def driver():
    """The bocpd_series program: $BOCPD_SERIES if set, otherwise the newest one
    under a build folder at the top of the repository, optimized builds first."""
    given = os.environ.get("BOCPD_SERIES")
    if given:
        if not pathlib.Path(given).is_file():
            raise SystemExit("BOCPD_SERIES is set to %s, which is not a file" % given)
        return pathlib.Path(given)
    found = [p for folder in REPO.glob("build*") for p in folder.rglob("bocpd_series*")
             if p.is_file() and p.suffix in ("", ".exe")]
    if not found:
        raise SystemExit("bocpd_series is not built. From the top of the repository:\n"
                         "    cmake -S . -B build\n"
                         "    cmake --build build --config Release\n"
                         "or set BOCPD_SERIES to the program's path.")
    return max(found, key=lambda p: ("Debug" not in p.parts, p.stat().st_mtime))


def run(x, lam, capacity, prior, grid=None):
    """Runs the library over x. Returns the per-step table and the '# key: value'
    lines printed above it."""
    args = [str(driver()), repr(float(lam)), str(capacity)] + [repr(float(v)) for v in prior]
    if grid:
        args += [str(grid[0]), repr(float(grid[1]))]
    done = subprocess.run(args, input="".join("%.17g\n" % v for v in x), capture_output=True,
                          text=True)
    if done.returncode != 0:
        raise SystemExit("bocpd_series failed: " + done.stderr.strip())
    meta = {}
    for line in done.stdout.splitlines():
        if not line.startswith("#"):
            break
        key, _, value = line[1:].partition(":")
        meta[key.strip()] = value.strip()
    return pd.read_csv(io.StringIO(done.stdout), comment="#"), meta


def run_start(steps):
    """Index of the first bar of the most likely current run, at every step."""
    t = steps["t"].to_numpy()
    return t - np.maximum(steps["map_runlength"].to_numpy(), 1) + 1


def backtrack(steps):
    """First bar of each run the detector settled on, oldest first."""
    start = run_start(steps)
    starts, t = [], len(start) - 1
    while t >= 0:
        s = int(start[t])
        starts.append(s)
        t = s - 1
    return starts[::-1]


def segments(x, starts):
    """Per run: its first bar, its length, and the mean and scatter of x in it."""
    edges = list(starts) + [len(x)]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        part = x[a:b]
        rows.append((a, b - a, float(part.mean()),
                     float(part.std(ddof=1)) if b - a > 1 else float("nan")))
    return pd.DataFrame(rows, columns=["start", "length", "mean", "sd"])


def delays(steps, starts):
    """Per change: bars until the most likely run first began within TOL of it.
    -1 if that never happened before the next change."""
    start = run_start(steps)
    edges = list(starts[1:]) + [len(start)]
    out = []
    for s, nxt in zip(edges[:-1], edges[1:]):
        hit = np.flatnonzero(np.abs(start[s:nxt] - s) <= TOL)
        out.append(int(hit[0]) + 1 if len(hit) else -1)
    return np.array(out, dtype=np.int64)


def detect(x, per_day):
    """Runs the library over x, then over shuffled copies of it as a control."""
    lam = EXPECTED_RUN_DAYS * per_day
    capacity = 4096 if per_day == 1 else 16384
    prior = (float(np.mean(x[:200 * per_day])), KAPPA0, ALPHA0, 1.0)
    steps, meta = run(x, lam, capacity, prior, GRID)
    used = prior[:3] + (float(meta["beta0"]),)
    starts = backtrack(steps)

    rng = np.random.default_rng(20261209)
    shuffled = [len(backtrack(run(rng.permutation(x), lam, capacity, used)[0])) - 1
                for _ in range(SHUFFLES if per_day == 1 else 2)]
    seg = segments(x, starts)
    return {"steps": steps, "starts": starts, "seg": seg, "shuffled": shuffled,
            "delay": delays(steps, starts), "lam": lam, "prior": used,
            "sd": float(np.sqrt(np.nanmean(seg["sd"].to_numpy() ** 2)))}


def sooner(new, old, bar_days):
    """On the changes both readings settled on, within TOL bars of each other,
    how many days sooner the new reading's alert came."""
    mine, theirs = np.array(new["starts"][1:]), np.array(old["starts"][1:])
    gain = []
    if len(mine) == 0:
        return np.array(gain)
    for i, s in enumerate(theirs):
        j = int(np.abs(mine - s).argmin())
        if abs(int(mine[j]) - int(s)) <= TOL and old["delay"][i] > 0 and new["delay"][j] > 0:
            gain.append(((s + old["delay"][i]) - (mine[j] + new["delay"][j])) * bar_days)
    return np.array(gain)


def summary(label, r, bar_days):
    d = r["delay"][r["delay"] > 0]
    if len(d) == 0:
        print("%-16s no changes (shuffled: %s)" % (label, " ".join(map(str, r["shuffled"]))))
        return
    print("%-16s %4d changes (shuffled: %s), scatter within a run %.2f, delay median %g bars "
          "= %.1f days, 90th percentile %.0f bars"
          % (label, len(r["starts"]) - 1, " ".join(map(str, r["shuffled"])), r["sd"],
             np.median(d), np.median(d) * bar_days, np.quantile(d, 0.9)))


# ----------------------------------------------------------------------------
# The figure
# ----------------------------------------------------------------------------

# Sizes are in screen pixels: laid out at 100 px per inch, saved at twice that
PX = 72.0 / 100.0
WIDTH = 880
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "library": "#257de0", "context": "#8f8f8f", "band": "#f1f1f1"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "library": "#338ced", "context": "#7a7a7a", "band": "#242424"},
}
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def add_axes(fig, left, top, width, height, theme):
    """An axes placed in pixels from the top left corner of the figure."""
    fig_h = fig.get_figheight() * 100.0
    ax = fig.add_axes([left / WIDTH, 1.0 - (top + height) / fig_h, width / WIDTH, height / fig_h])
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.spines["bottom"].set_linewidth(1 * PX)
    ax.tick_params(axis="both", which="both", length=0, pad=6 * PX, labelsize=12 * PX,
                   labelcolor=theme["ink2"])
    ax.grid(axis="y", color=theme["grid"], linewidth=1 * PX)
    ax.set_axisbelow(True)
    return ax


def panel_header(ax, title, handles, theme, lift):
    """Panel title on the left and its legend on the right, `lift` px above the plot."""
    y = 1.0 + lift / ax.bbox.height
    ax.text(0.0, y, title, transform=ax.transAxes, fontsize=13 * PX, fontweight=600,
            color=theme["ink"], ha="left", va="bottom")
    if handles:
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, y),
                  ncols=len(handles), frameon=False, fontsize=12 * PX, labelcolor=theme["ink2"],
                  handlelength=1.5, handletextpad=0.5, columnspacing=1.4, borderaxespad=0.0,
                  borderpad=0.0)


def log_axis(ax, ticks, labels, low, high):
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(labels)


def day_month(stamp, year=False):
    return pd.Timestamp(stamp).strftime("%d %b %Y" if year else "%d %b").lstrip("0")


def draw(path, title, subtitle, panel_title, b, raw, r, window, unit, labelled, theme):
    """Price, the reading with its level in each run, the run length as it was
    reported at the time, and p_changepoint, over bars window[0]:window[1]."""
    steps, starts = r["steps"], r["starts"]
    time = b["time"].to_numpy()
    step = np.diff(time).min()
    lo, hi = window
    t = time[lo:hi]
    weekends = unit != "day"

    left, plot_w = 62, WIDTH - 62 - 22
    heights, tops = [150, 170, 130, 70], [118, 328, 558, 748]
    fig_h = tops[-1] + heights[-1] + 44
    fig = plt.figure(figsize=(WIDTH / 100.0, fig_h / 100.0), dpi=100)
    fig.patch.set_facecolor(theme["surface"])
    fig.text(22 / WIDTH, 1.0 - 30 / fig_h, title, fontsize=16 * PX, fontweight=600,
             color=theme["ink"], ha="left", va="baseline")
    fig.text(22 / WIDTH, 1.0 - 51 / fig_h, subtitle, fontsize=12.5 * PX, color=theme["ink2"],
             ha="left", va="baseline")
    axes = [add_axes(fig, left, top, plot_w, h, theme) for top, h in zip(tops, heights)]

    inside = [s for s in starts[1:] if lo <= s < hi]
    for ax in axes:
        ax.set_xlim(t[0], t[-1] + step)
        if weekends:
            d = pd.Timestamp(t[0]).normalize()
            while d <= pd.Timestamp(t[-1]):
                if d.dayofweek == 5:
                    ax.axvspan(d, d + pd.Timedelta(days=2), color=theme["band"], linewidth=0,
                               zorder=0)
                d += pd.Timedelta(days=1)
        for s in inside:
            ax.axvline(time[s], color=theme["axis"], linewidth=1 * PX, zorder=1)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # Price
    ax = axes[0]
    close = b["close"].to_numpy()[lo:hi]
    ax.plot(t, close, color=theme["context"], linewidth=1.25 * PX, zorder=3)
    if close.max() / close.min() > 4:
        decades = 10.0 ** np.arange(np.floor(np.log10(close.min())) - 1,
                                    np.ceil(np.log10(close.max())) + 1)
        ticks = [v for v in np.outer(decades, [1, 2, 5]).ravel()
                 if close.min() / 1.15 <= v <= close.max() * 1.15]
        log_axis(ax, ticks, [format_price(v) for v in ticks], close.min() / 1.15,
                 close.max() * 1.15)
    else:
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_price(v)))
    for s in labelled:
        ax.annotate(day_month(time[s], year=True), xy=(time[s], 1.0),
                    xycoords=("data", "axes fraction"), xytext=(4 * PX, 5 * PX),
                    textcoords="offset points", fontsize=12 * PX, color=theme["ink2"],
                    ha="left", va="bottom")
    handles = [Line2D([], [], color=theme["axis"], linewidth=1 * PX,
                      label="change found by the detector")]
    if weekends:
        handles.append(Patch(facecolor=theme["band"], linewidth=0, label="weekend"))
    panel_header(ax, "Price, US dollars", handles, theme, 30 if labelled else 10)

    # The reading, and its level in each run. The level is taken from the series
    # drawn here, which for sub-daily bars still has its weekly pattern.
    ax = axes[1]
    shown = np.exp(raw)
    ax.plot(t, shown[lo:hi], color=theme["context"], linewidth=1 * PX, zorder=3)
    level = np.exp(segments(raw, starts)["mean"].to_numpy())
    xs = [time[a] for a in starts] + [time[-1] + step]
    ax.step(xs, list(level) + [level[-1]], where="post", color=theme["library"],
            linewidth=2 * PX, zorder=4, solid_joinstyle="miter")
    part = shown[lo:hi]
    ticks = [v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
             if part.min() / 1.3 <= v <= part.max() * 1.3]
    log_axis(ax, ticks, ["%g%%" % v for v in ticks], part.min() / 1.3, part.max() * 1.3)
    panel_header(ax, panel_title, [
        Line2D([], [], color=theme["context"], linewidth=1 * PX, label="each %s" % unit),
        Line2D([], [], color=theme["library"], linewidth=2 * PX, label="level in each run"),
    ], theme, 10)

    # Run length as it was reported at the time
    ax = axes[2]
    run_len = steps["map_runlength"].to_numpy()[lo:hi]
    ax.plot(t, run_len, color=theme["library"], linewidth=1.5 * PX, zorder=4,
            solid_joinstyle="round")
    ax.set_ylim(0, max(run_len.max(), 1) * 1.08)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    panel_header(ax, "Run length: %ss since the last change, as reported at the time" % unit,
                 [], theme, 10)

    ax = axes[3]
    ax.plot(t, steps["p_changepoint"].to_numpy()[lo:hi], color=theme["library"],
            linewidth=1.5 * PX, zorder=4)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    panel_header(ax, "p_changepoint: probability that the run is at most 4 %ss long"
                 % ("bar" if unit.endswith("bar") else unit), [], theme, 10)
    if weekends:
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: day_month(mdates.num2date(v))))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    print("wrote", path.relative_to(REPO).as_posix())


def format_price(v):
    if v >= 1000:
        return "%gk" % (v / 1000.0)
    return "%g" % v


# ----------------------------------------------------------------------------

def utc_day(text):
    return datetime.datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)


def main():
    parser = argparse.ArgumentParser(
        description="Find changes in the volatility of a Binance market with the BOCPD library.")
    parser.add_argument("--bar", choices=["1d", "4h", "1h"], default="1d")
    parser.add_argument("--reading", choices=list(PANEL), default="realized-range")
    parser.add_argument("--finer", choices=["1h", "5m"],
                        help="bars the realized readings are built from "
                             "(default: 1h for daily bars, 5m for shorter ones)")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", type=utc_day, default=utc_day("2017-08-18"),
                        help="first day, YYYY-MM-DD in UTC (default: 2017-08-18)")
    parser.add_argument("--end", type=utc_day, default=utc_day("2026-12-09"),
                        help="day after the last, YYYY-MM-DD in UTC (default: 2026-12-09)")
    args = parser.parse_args()

    bar, kind, symbol = args.bar, args.reading, args.symbol.upper()
    finer_bar = args.finer or FINER[bar]
    if BAR_MS[finer_bar] >= BAR_MS[bar]:
        parser.error("--finer must be shorter than --bar")
    per_day = DAY_MS // BAR_MS[bar]
    bar_days = 1.0 / per_day
    unit = UNIT[bar]
    realized = kind.startswith("realized")
    driver()                                    # fail now, not after the download

    b = load(symbol, bar, args.start, args.end)
    if len(b) < 400 * per_day:
        raise SystemExit("need at least 400 days of bars, have %d bars" % len(b))
    finer = load(symbol, finer_bar, args.start, args.end) if realized else None
    x, raw = reading(kind, b, finer)

    print("%s, %s bars, reading %s%s" % (symbol, bar, kind,
                                        ", from %s bars" % finer_bar if realized else ""))
    r = detect(x, per_day)
    summary(kind, r, bar_days)
    if kind != "range":
        old = detect(reading("range", b, None)[0], per_day)
        summary("range", old, bar_days)
        gain = sooner(r, old, bar_days)
        if len(gain):
            print("on the %d changes both found: alert sooner by median %.1f days, mean %.1f; "
                  "sooner in %d, later in %d" % (len(gain), np.median(gain), gain.mean(),
                                                 (gain > 0).sum(), (gain < 0).sum()))

    # The changes, one per line. Levels are of the reading as drawn in the figure.
    starts = r["starts"]
    level = np.exp(segments(raw, starts)["mean"].to_numpy())
    table = pd.DataFrame({
        "change": b["time"].iloc[starts[1:]].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
        "level_before_pct": np.round(level[:-1], 3),
        "level_after_pct": np.round(level[1:], 3),
        "ratio": np.round(level[1:] / level[:-1], 2),
        "bars_until_seen": r["delay"],
        "run_length_bars": r["seg"]["length"].to_numpy()[1:],
    })
    RESULTS.mkdir(exist_ok=True)
    stem = "%s-%s-%s" % (symbol.lower(), bar, kind)
    table.to_csv(RESULTS / ("changes-%s.csv" % stem), index=False)
    print("wrote", (RESULTS / ("changes-%s.csv" % stem)).relative_to(REPO).as_posix())

    n = len(b)
    asset = NAMES.get(symbol, symbol)
    if bar == "1d":
        # The whole period, with dates on the four largest rises that fit side by side
        window, labelled = (0, n), []
        settled = np.array(starts[1:])
        for i in np.argsort(-np.diff(np.log(level))):
            if len(labelled) < 4 and all(abs(int(settled[i]) - s) > 300 for s in labelled):
                labelled.append(int(settled[i]))
        title = "%s, daily: %d changes in volatility found" % (asset, len(starts) - 1)
        subtitle = ("%s daily bars from Binance, %s to %s  ·  expected run length %d  ·  "
                    "same values shuffled: %d changes"
                    % (format(n, ","), b["time"].iloc[0].strftime("%b %Y"),
                       b["time"].iloc[-1].strftime("%b %Y"), r["lam"], max(r["shuffled"])))
    else:
        window, labelled = (n - 42 * per_day, n), []
        shown = sum(window[0] <= s < n for s in starts[1:])
        title = "%s, %s bars: the last six weeks, %d changes" % (asset, bar, shown)
        subtitle = ("%s to %s UTC  ·  expected run length %s bars  ·  weekly pattern removed "
                    "before detection" % (day_month(b["time"].iloc[window[0]]),
                                          day_month(b["time"].iloc[-1], year=True),
                                          format(r["lam"], ",")))
    panel = PANEL[kind] % {"unit": unit, "finer": FINER_NAME[finer_bar]}
    for theme_name, theme in THEMES.items():
        draw(RESULTS / ("%s-%s.png" % (stem, theme_name)), title, subtitle, panel, b, raw, r,
             window, unit, sorted(labelled), theme)


if __name__ == "__main__":
    main()
