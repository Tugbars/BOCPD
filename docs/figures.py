"""Draws the figures in the README, and prints its tables, from the data that
figures.c produces.

    figures accuracy             > docs/accuracy.csv
    figures repeat               > docs/repeat.csv
    figures speed 2 "one P-core" > docs/speed.csv
    python docs/figures.py

Each figure is written twice, for light and for dark pages. Needs matplotlib and
pandas.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

HERE = pathlib.Path(__file__).resolve().parent

# Sizes below are in screen pixels. The figure is laid out at 100 px per inch and
# saved at twice that, so one pixel here is two in the file.
PX = 72.0 / 100.0
WIDTH = 880
SAVE_DPI = 200

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2",
        "library": "#257de0", "truth": "#f47230", "context": "#8f8f8f",
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c",
        "grid": "#303030", "axis": "#474747",
        "library": "#338ced", "truth": "#e76624", "context": "#7a7a7a",
    },
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = True


def read_csv(name):
    """Returns the table and the '# key: value' lines above it."""
    path = HERE / name
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, _, value = line[1:].partition(":")
            meta[key.strip()] = value.strip()
    table = pd.read_csv(path, comment="#", keep_default_na=False, encoding="utf-8")
    return table, meta


def new_figure(height, theme):
    fig = plt.figure(figsize=(WIDTH / 100.0, height / 100.0), dpi=100)
    fig.patch.set_facecolor(theme["surface"])
    return fig


def add_axes(fig, left, top, width, height, theme):
    """An axes placed in pixels from the top left corner of the figure."""
    fig_h = fig.get_figheight() * 100.0
    ax = fig.add_axes([left / WIDTH, 1.0 - (top + height) / fig_h,
                       width / WIDTH, height / fig_h])
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.spines["bottom"].set_linewidth(1 * PX)
    ax.tick_params(axis="both", length=0, pad=6 * PX, labelsize=12 * PX,
                   labelcolor=theme["ink2"])
    ax.grid(axis="y", color=theme["grid"], linewidth=1 * PX)
    ax.set_axisbelow(True)
    return ax


def heading(fig, title, subtitle, theme, left):
    fig_h = fig.get_figheight() * 100.0
    fig.text(left / WIDTH, 1.0 - 30 / fig_h, title, fontsize=16 * PX, fontweight=600,
             color=theme["ink"], ha="left", va="baseline")
    fig.text(left / WIDTH, 1.0 - 51 / fig_h, subtitle, fontsize=12.5 * PX,
             color=theme["ink2"], ha="left", va="baseline")


def panel_header(ax, title, handles, theme, lift):
    """Panel title on the left and its legend on the right, `lift` px above the plot."""
    y = 1.0 + lift / ax.bbox.height
    ax.text(0.0, y, title, transform=ax.transAxes, fontsize=13 * PX, fontweight=600,
            color=theme["ink"], ha="left", va="bottom")
    if handles:
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, y),
                  ncols=len(handles), frameon=False, fontsize=12 * PX,
                  labelcolor=theme["ink2"], handlelength=1.5, handletextpad=0.5,
                  columnspacing=1.4, borderaxespad=0.0, borderpad=0.0)


def save(fig, name, theme_name, theme):
    path = HERE / ("%s-%s.png" % (name, theme_name))
    fig.savefig(path, dpi=SAVE_DPI, facecolor=theme["surface"])
    plt.close(fig)
    print("wrote", path.name)


# ----------------------------------------------------------------------------
# Accuracy
# ----------------------------------------------------------------------------

def draw_accuracy(theme_name, theme):
    data, meta = read_csv("accuracy.csv")
    t = data["t"].to_numpy()
    changes = data[data["change"] != ""]

    left, plot_w = 62, WIDTH - 62 - 22
    heights = [150, 150, 84, 132]
    tops = [128, 342, 556, 704]
    fig_h = tops[-1] + heights[-1] + 62
    fig = new_figure(fig_h, theme)

    heading(fig, "One series with five known changes",
            "%s observations  ·  expected run length %s  ·  max run length %s"
            % (format(len(data), ","), meta["hazard_lambda"], meta["max_run_length"]),
            theme, 22)

    axes = [add_axes(fig, left, top, plot_w, h, theme) for top, h in zip(tops, heights)]
    for ax in axes:
        ax.set_xlim(0, len(data))
        for tau in changes["t"]:
            ax.axvline(tau, color=theme["axis"], linewidth=1 * PX, zorder=1)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # The series, and what generated it
    ax = axes[0]
    mean, sd = data["mean"].to_numpy(), data["sd"].to_numpy()
    ax.fill_between(t, mean - 2 * sd, mean + 2 * sd, color=theme["truth"], alpha=0.12,
                    linewidth=0, zorder=2)
    ax.plot(t, data["x"], color=theme["context"], linewidth=1 * PX, zorder=3)
    ax.plot(t, mean, color=theme["truth"], linewidth=2 * PX, zorder=4,
            solid_joinstyle="round")
    ax.set_ylim(-9, 14)
    ax.set_yticks([-5, 0, 5, 10])
    for tau, label in zip(changes["t"], changes["change"]):
        ax.annotate(label, xy=(tau, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4 * PX, 5 * PX), textcoords="offset points",
                    fontsize=12 * PX, color=theme["ink2"], ha="left", va="bottom")
    panel_header(ax, "Observations", [
        Line2D([], [], color=theme["context"], linewidth=1 * PX, label="observations"),
        Line2D([], [], color=theme["truth"], linewidth=2 * PX, label="true mean"),
        Patch(facecolor=theme["truth"], alpha=0.25, linewidth=0,
              label="± 2 standard deviations"),
    ], theme, 30)

    # Where the detector thinks the current run began
    ax = axes[1]
    ax.plot(t, data["true_run"], color=theme["truth"], linewidth=6 * PX, alpha=0.40,
            zorder=3, solid_joinstyle="round")
    ax.plot(t, data["map_run"], color=theme["library"], linewidth=2 * PX, zorder=4,
            solid_joinstyle="round")
    ax.set_ylim(0, 340)
    ax.set_yticks([0, 100, 200, 300])
    panel_header(ax, "Run length: observations since the last change", [
        Line2D([], [], color=theme["truth"], linewidth=6 * PX, alpha=0.40, label="true"),
        Line2D([], [], color=theme["library"], linewidth=2 * PX,
               label="most likely, per the library"),
    ], theme, 10)

    # The short-run probability
    ax = axes[2]
    ax.plot(t, data["p_changepoint"], color=theme["library"], linewidth=2 * PX, zorder=4,
            solid_joinstyle="round")
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    panel_header(ax, "p_changepoint: probability that the run is at most 4 observations long",
                 [], theme, 10)

    # How far the reported distribution is from the right one
    ax = axes[3]
    ax.set_yscale("log")
    ax.plot(t, data["l1_same_rules"], color=theme["context"], linewidth=1.5 * PX, zorder=3)
    ax.plot(t, data["l1_exact"], color=theme["library"], linewidth=1.5 * PX, zorder=4)
    ax.set_ylim(1e-11, 1e-2)
    ax.yaxis.set_major_locator(FixedLocator([1e-9, 1e-6, 1e-3]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["10⁻⁹", "10⁻⁶", "10⁻³"])
    ax.set_xticks(range(0, len(data) + 1, 200))
    ax.set_xticklabels([format(v, ",") for v in range(0, len(data) + 1, 200)])
    ax.set_xlabel("observation", fontsize=12 * PX, color=theme["ink2"], labelpad=6 * PX)
    panel_header(ax, "Difference from the exact distribution, summed over run lengths", [
        Line2D([], [], color=theme["library"], linewidth=2 * PX, label="library"),
        Line2D([], [], color=theme["context"], linewidth=2 * PX,
               label="its arithmetic alone"),
    ], theme, 10)

    save(fig, "accuracy", theme_name, theme)


# ----------------------------------------------------------------------------
# Performance
# ----------------------------------------------------------------------------

def format_time(ns):
    if ns < 1000:
        return "%.0f ns" % ns
    if ns < 10000:
        return "%.1f µs" % (ns / 1000.0)
    return "%.0f µs" % (ns / 1000.0)


def draw_performance(theme_name, theme):
    data, meta = read_csv("speed.csv")
    library = data[data["implementation"] == "library"]
    textbook = data[data["implementation"] == "textbook"]
    sizes = library["max_run_length"].to_numpy()

    cpu = meta["cpu"].replace("(R)", "").replace("(TM)", "")
    fig_h = 470
    fig = new_figure(fig_h, theme)
    heading(fig, "Time per observation",
            "Every run length alive  ·  %s, %s  ·  %s" % (cpu, meta["core"], meta["compiler"]),
            theme, 22)

    ax = add_axes(fig, 70, 84, WIDTH - 70 - 200, fig_h - 84 - 64, theme)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(sizes[0] / 1.25, sizes[-1] * 1.25)
    ax.set_ylim(30, 300000)

    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([format(int(v), ",") for v in sizes])
    ax.yaxis.set_major_locator(FixedLocator([100, 1000, 10000, 100000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels(["100 ns", "1 µs", "10 µs", "100 µs"])
    ax.set_xlabel("run lengths tracked (max_run_length)", fontsize=12 * PX,
                  color=theme["ink2"], labelpad=8 * PX)

    series = [
        (textbook, theme["context"], "textbook implementation", 400),
        (library, theme["library"], "this library", 600),
    ]
    for rows, color, name, weight in series:
        x = rows["max_run_length"].to_numpy()
        y = rows["ns_median"].to_numpy()
        ax.plot(x, y, color=color, linewidth=2 * PX, zorder=4, solid_capstyle="round",
                marker="o", markersize=9 * PX, markerfacecolor=color,
                markeredgecolor=theme["surface"], markeredgewidth=2 * PX)
        ax.annotate(name, xy=(x[-1], y[-1]), xytext=(12 * PX, 3 * PX),
                    textcoords="offset points", fontsize=12.5 * PX, fontweight=weight,
                    color=theme["ink"], ha="left", va="bottom")
        ax.annotate(format_time(y[-1]) + " at " + format(int(x[-1]), ","),
                    xy=(x[-1], y[-1]), xytext=(12 * PX, -3 * PX),
                    textcoords="offset points", fontsize=12 * PX, color=theme["ink2"],
                    ha="left", va="top")

    # The gap between the two, marked where it is widest in the picture's middle
    mid = len(sizes) // 2 - 1
    x = sizes[mid]
    low = library["ns_median"].to_numpy()[mid]
    high = textbook["ns_median"].to_numpy()[mid]
    ax.plot([x, x], [low * 1.22, high / 1.22], color=theme["axis"], linewidth=1 * PX,
            zorder=2)
    ax.annotate("%.0f×" % (high / low), xy=(x, (low * high) ** 0.5),
                xytext=(7 * PX, 0), textcoords="offset points", fontsize=12 * PX,
                color=theme["ink2"], ha="left", va="center")

    save(fig, "performance", theme_name, theme)


# ----------------------------------------------------------------------------
# The numbers the README quotes
# ----------------------------------------------------------------------------

def print_tables():
    steps, _ = read_csv("accuracy.csv")
    changes = steps[steps["change"] != ""]
    series, meta = read_csv("repeat.csv")
    n = len(series)

    print()
    print("| Change | Observations until detected | Error in its location | "
          "`p_changepoint` passed 0.5 |")
    print("|---|---|---|---|")
    for c, (_, row) in enumerate(changes.iterrows(), start=1):
        delay = series["detected_after_%d" % c]
        error = series["location_error_%d" % c].abs()
        peak = series["peak_p_%d" % c]
        assert (delay > 0).all()
        print("| %s, at %s | %.0f (%.0f) | %.0f (%.0f) | %d of %d |"
              % (row["change"], format(int(row["t"]), ","), delay.median(),
                 delay.quantile(0.9), error.median(), error.quantile(0.9),
                 (peak > 0.5).sum(), n))

    total = int(meta["steps"])
    print()
    print("series: %d, every change detected in each: %s"
          % (n, all((series["detected_after_%d" % c] > 0).all()
                    for c in range(1, len(changes) + 1))))
    print("most likely run starts within 3 of the truth: median %.1f%% of steps"
          % (100.0 * (series["steps_within_3"] / total).median()))
    print("most likely run length equal to the exact one: %s of %s steps"
          % (format(int(series["agrees_with_exact"].sum()), ","), format(total * n, ",")))
    print("stray episodes per series: median %.0f, 90th percentile %.0f"
          % (series["stray_episodes"].median(), series["stray_episodes"].quantile(0.9)))
    print("largest difference from the exact distribution, per series: "
          "median %.1e, 90th percentile %.1e, largest %.1e"
          % (series["worst_l1_exact"].median(), series["worst_l1_exact"].quantile(0.9),
             series["worst_l1_exact"].max()))
    print("  arithmetic alone: median %.1e, largest %.1e"
          % (series["worst_l1_same_rules"].median(), series["worst_l1_same_rules"].max()))
    print("series in the figure: detected after %s, located %s off, largest difference %.1e"
          % (series.loc[0, ["detected_after_%d" % c for c in range(1, 6)]].astype(int).tolist(),
             series.loc[0, ["location_error_%d" % c for c in range(1, 6)]].astype(int).tolist(),
             steps["l1_exact"].max()))

    speed, meta = read_csv("speed.csv")
    library = speed[speed["implementation"] == "library"].set_index("max_run_length")
    textbook = speed[speed["implementation"] == "textbook"].set_index("max_run_length")

    print()
    print("| Run lengths tracked | This library | Observations per second | "
          "Textbook implementation | Ratio |")
    print("|---|---|---|---|---|")
    for size in library.index:
        fast, slow = library.loc[size, "ns_median"], textbook.loc[size, "ns_median"]
        rate = 1e3 / fast
        rate = ("%.1f" if rate >= 1 else "%.2f") % rate + " million"
        print("| %s | %s | %s | %s | %.0f× |"
              % (format(int(size), ","), format_time(fast), rate, format_time(slow),
                 slow / fast))
    per_run = library["ns_median"] / library["active_run_lengths"]
    print()
    print("ns per run length: %.2f at %d, %.2f at %d"
          % (per_run.iloc[0], library.index[0], per_run.iloc[-1], library.index[-1]))
    print("%s, %s, %s, %s timings per point"
          % (meta["cpu"], meta["core"], meta["compiler"], meta["samples_per_point"]))
    print("run lengths alive in the figure's series: %.0f on average, %d at most"
          % (steps["active_len"].mean(), steps["active_len"].max()))


if __name__ == "__main__":
    for name, theme in THEMES.items():
        draw_accuracy(name, theme)
        draw_performance(name, theme)
    print_tables()
