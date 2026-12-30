from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from scipy.stats import gaussian_kde

from .constants import STORM_THRESHOLD

FONT = "Times New Roman" if "Times New Roman" in {
    font.name for font in font_manager.fontManager.ttflist} else "Liberation Serif"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT],
    "font.size": 10,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

COLUMN_WIDTH = 238.25 / 72.27
CASE_SIZE = (7.0, 5.6)
SOL_NAME = "Sol"

SOL_COLOR = "#818cf8"
BENCHMARK_COLOR = "#a5b4fc"
QUIET_COLOR = "#e0e7ff"
RECALL_COLOR = "#4338ca"
F2_COLOR = "#6366f1"

INK = "#222222"
STORM_BAND = "#e6edf3"
SPEED_COLOR = "#ee7733"
BZ_COLOR = "#009988"
DST_COLOR = "#cc3311"
DISTURBANCE_COLOR = "#0077bb"

CORRELATION_SIZE = (237.943 / 72, 202.56 / 72)
DISTRIBUTION_HEIGHT = 194.4 / 72
DISTRIBUTION_COLOR = "orange"
THRESHOLD_COLOR = "red"
DISTRIBUTION_BINS = 50

CASE_START = "2022-02-03 08:00"
CASE_END = "2022-02-05 11:00"
CASE_HORIZON = 24

BENCHMARK_PANELS = {
    "recall": {"label": "Recall", "height": 115.479, "xlim": (0, 1.12)},
    "f2": {"label": "F$_2$ score", "height": 115.479, "xlim": (0, 1.12)},
    "flops": {"label": "FLOPs per forecast", "height": 117.612, "xlim": (1, 1e12)},
}

INK_STYLE = {"text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
             "xtick.color": INK, "ytick.color": INK}

ERROR_STYLE = {"ecolor": "black", "capsize": 3, "elinewidth": 0.8, "capthick": 0.8}


def save_figure(
        figure: plt.Figure,
        path: str | Path,
        tight: bool = False
    ) -> None:

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight" if tight else None, pad_inches=0.02)
    plt.close(figure)


def format_flops(value: float) -> str:
    for size, suffix in [(1e9, "G"), (1e6, "M"), (1e3, "K")]:
        if value >= size:
            return f"{value / size:.1f}{suffix}"
    return f"{value:.0f}"


def draw_bars(
        axis: plt.Axes,
        names: list[str],
        values: np.ndarray,
        errors: np.ndarray | None,
        labels: list[str],
        colors: list[str]
    ) -> None:

    positions = np.arange(len(names))
    axis.barh(positions, values, xerr=errors, color=colors, error_kw=ERROR_STYLE)
    axis.set_yticks(positions, names)
    axis.invert_yaxis()

    ends = values + errors if errors is not None else values

    for position, end, label in zip(positions, ends, labels):
        axis.text(end, position, f" {label}", va="center")


def plot_benchmark(
        summary: pd.DataFrame,
        metric: str,
        path: str | Path
    ) -> None:

    panel = BENCHMARK_PANELS[metric]
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, panel["height"] / 72))

    if metric == "flops":
        data = summary.sort_values("flops")
        values = data["flops"].to_numpy(dtype=float)
        errors = None
        labels = [format_flops(value) for value in values]
        axis.set_xscale("log")
        axis.set_xticks([1e0, 1e3, 1e6, 1e9, 1e12])
    else:
        data = summary.sort_values(f"{metric}_mean", ascending=False)
        values = data[f"{metric}_mean"].to_numpy(dtype=float)
        errors = data[f"{metric}_std"].to_numpy(dtype=float)
        labels = [f"{value:.3f}" for value in values]
        axis.set_xticks(np.arange(0, 1.01, 0.2))

    names = data["model"].tolist()
    colors = [SOL_COLOR if name == SOL_NAME else BENCHMARK_COLOR for name in names]
    draw_bars(axis, names, values, errors, labels, colors)
    axis.set_xlim(*panel["xlim"])
    axis.set_xlabel(panel["label"])

    figure.tight_layout(pad=0.3)
    save_figure(figure, path)


def plot_confusion_matrix(
        counts: dict[str, int],
        path: str | Path
    ) -> None:

    total = sum(counts[key] for key in ("tp", "fp", "fn", "tn"))
    cells = [("tp", "TP", 0, 1, SOL_COLOR), ("fp", "FP", 1, 1, BENCHMARK_COLOR),
             ("fn", "FN", 0, 0, BENCHMARK_COLOR), ("tn", "TN", 1, 0, QUIET_COLOR)]

    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 151 / 72))

    for key, name, x, y, color in cells:
        axis.add_patch(Rectangle((x + 0.02, y + 0.02), 0.96, 0.96, color=color, linewidth=0))
        axis.text(x + 0.5, y + 0.5, f"{name}\n{counts[key]:,}\n({100 * counts[key] / total:.2f}%)",
                  ha="center", va="center", linespacing=1.15)

    axis.set(xlim=(0, 2), ylim=(0, 2), aspect="equal", xlabel="Observed", ylabel="Sol forecast")
    axis.set_xticks([0.5, 1.5], ["Storm", "No storm"])
    axis.set_yticks([1.5, 0.5], ["Storm", "No storm"])
    axis.xaxis.tick_top()
    axis.xaxis.set_label_position("top")
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)

    figure.tight_layout(pad=0.3)
    save_figure(figure, path, tight=True)


def plot_horizon(
        results: pd.DataFrame,
        path: str | Path
    ) -> None:

    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 140 / 72))

    for column, color, marker, label in [("recall", RECALL_COLOR, "o", "Recall"),
                                         ("f2", F2_COLOR, "s", "F$_2$ score")]:
        axis.plot(results["horizon"], results[column], color=color, linewidth=1.6,
                  marker=marker, markersize=3, label=label)

    axis.set(xlabel="Forecast horizon N (h)", ylabel="Score", ylim=(0, 1),
             xticks=[1, 3, 6, 9, 12, 15, 18, 21, 24])
    axis.grid(alpha=0.3, linewidth=0.5)
    axis.legend(loc="lower left", frameon=False, ncol=2)

    figure.tight_layout(pad=0.3)
    save_figure(figure, path)


def plot_dst_range_recall(
        results: pd.DataFrame,
        path: str | Path
    ) -> None:

    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 113.6 / 72))

    values = results["recall_mean"].to_numpy(dtype=float)
    errors = results["recall_std"].to_numpy(dtype=float)
    labels = [f"{value:.3f}" for value in values]
    draw_bars(axis, results["dst_range"].tolist(), values, errors, labels,
              [SOL_COLOR] * len(results))

    axis.set_xlim(0, 1.42)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_xlabel("Recall")
    axis.set_ylabel("Dst (nT)", rotation=0, ha="center", va="bottom")

    axis.yaxis.set_label_coords(-0.18, 1.0)
    figure.subplots_adjust(left=0.514, right=0.986, top=0.894, bottom=0.276)
    save_figure(figure, path)


def shade_storms(
        axis: plt.Axes,
        storm_times: pd.Series
    ) -> None:

    for time in storm_times:
        axis.axvspan(time, time + pd.Timedelta(hours=1), color=STORM_BAND, linewidth=0, zorder=0)


def style_axis(
        axis: plt.Axes,
        ylabel: str
    ) -> None:

    axis.spines[["top", "right"]].set_visible(False)
    axis.set_ylabel(ylabel)
    axis.yaxis.set_label_coords(-0.075, 0.5)


def add_title(
        axis: plt.Axes,
        title: str
    ) -> None:

    axis.annotate(title, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -9),
                  textcoords="offset points", ha="center", va="top", fontsize=9.5)


def plot_case_study(
        data: pd.DataFrame,
        path: str | Path,
        start: str = CASE_START,
        end: str = CASE_END,
        horizon: int = CASE_HORIZON
    ) -> None:

    with plt.rc_context(INK_STYLE):
        draw_case_study(data, path, start, end, horizon)


def draw_case_study(
        data: pd.DataFrame,
        path: str | Path,
        start: str,
        end: str,
        horizon: int
    ) -> None:

    data = data.assign(time=pd.to_datetime(data["time"]))
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    observed = data[(data["time"] >= start) & (data["time"] < end)]
    forecast_time = data["time"] + pd.Timedelta(hours=horizon)
    forecast = data.assign(time=forecast_time)[(forecast_time >= start) & (forecast_time < end)]

    time = observed["time"]
    speed = observed["speed"].to_numpy(dtype=float)
    bz = observed["bz_gsm"].to_numpy(dtype=float)
    dst = observed["dst"].to_numpy(dtype=float)
    storm_times = time[dst <= STORM_THRESHOLD]

    figure, axes = plt.subplots(4, 1, figsize=CASE_SIZE, sharex=True,
                                gridspec_kw={"height_ratios": [1, 1, 1.25, 1.25]})
    figure.subplots_adjust(left=0.1, right=0.97, top=0.94, bottom=0.142, hspace=0.57)

    for axis in axes:
        shade_storms(axis, storm_times)
        axis.tick_params(labelbottom=False)

    axes[0].plot(time, speed, color=SPEED_COLOR, linewidth=1.4, zorder=3)
    style_axis(axes[0], "$V$ (km/s)")
    add_title(axes[0], "(a) Solar wind speed")

    axes[1].plot(time, bz, color=BZ_COLOR, linewidth=1.4, zorder=3)
    axes[1].fill_between(time, bz, 0, where=bz < 0, interpolate=True, color=BZ_COLOR,
                         alpha=0.25, linewidth=0, zorder=2)
    axes[1].axhline(0, color=INK, linewidth=0.7, zorder=1)
    style_axis(axes[1], "$B_z$ (nT)")
    add_title(axes[1], "(b) Interplanetary magnetic field, north\u2013south component")

    axes[2].plot(time, dst, color=DST_COLOR, linewidth=1.6, zorder=3)
    axes[2].fill_between(time, dst, STORM_THRESHOLD, where=dst <= STORM_THRESHOLD,
                         interpolate=True, color=DST_COLOR, alpha=0.25, linewidth=0, zorder=2)
    axes[2].axhline(STORM_THRESHOLD, color=INK, linewidth=0.7, zorder=1)
    axes[2].set_yticks([0, -30, -60])
    axes[2].set_ylim(15, -75)
    style_axis(axes[2], "Dst (nT)")
    add_title(axes[2], "(c) Disturbance storm time index (inverted axis)")

    axes[3].plot(forecast["time"], forecast["disturbance"].to_numpy(dtype=float),
                 color=DISTURBANCE_COLOR, linewidth=1.6, zorder=3)
    style_axis(axes[3], "$D(t)$")
    axes[3].tick_params(labelbottom=True)
    axes[3].set_xlim(start, end)
    axes[3].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    axes[3].xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{mdates.num2date(value).day} {mdates.num2date(value):%b %H:%M}"))
    axes[3].set_xlabel("Time (UTC)")
    axes[3].annotate("(d) Disturbance magnitude (Sol algorithm)", xy=(0.5, 0),
                     xycoords=axes[3].xaxis.label, xytext=(0, -5), textcoords="offset points",
                     ha="center", va="top", fontsize=9.5)

    legend_style = {"frameon": False, "fontsize": 8.5, "handlelength": 1.4,
                    "loc": "lower right", "bbox_to_anchor": (1, 1), "borderaxespad": 0.2}
    axes[1].legend(handles=[Patch(color=BZ_COLOR, alpha=0.25, linewidth=0,
                                  label="Southward $B_z$")], **legend_style)
    axes[2].legend(handles=[Patch(color=DST_COLOR, alpha=0.25, linewidth=0,
                                  label="Dst \u2264 \u221230 nT")], **legend_style)
    figure.legend(handles=[Patch(color=STORM_BAND, label="Storm hour")], loc="upper center",
                  bbox_to_anchor=(0.53, 1.0), frameon=False, fontsize=8.5, handlelength=1.4,
                  borderaxespad=0.2)

    save_figure(figure, path)


def plot_correlation(
        correlation: pd.DataFrame,
        path: str | Path
    ) -> None:

    figure, axis = plt.subplots(figsize=CORRELATION_SIZE)
    image = axis.imshow(correlation.to_numpy(dtype=float), cmap="Spectral", vmin=-1, vmax=1)
    positions = np.arange(len(correlation))

    axis.set_xticks(positions, correlation.columns, rotation=90)
    axis.set_yticks(positions, correlation.index)
    axis.set_xticks(positions[:-1] + 0.5, minor=True)
    axis.set_yticks(positions[:-1] + 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=0.5)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)

    colorbar = figure.colorbar(image, ax=axis, ticks=[-1, -0.5, 0, 0.5, 1], fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)

    figure.tight_layout(pad=0.3)
    save_figure(figure, path)


def plot_dst_distribution(
        dst: np.ndarray,
        path: str | Path
    ) -> None:

    dst = np.asarray(dst, dtype=float)
    dst = dst[np.isfinite(dst)]
    bins = np.linspace(dst.min(), dst.max(), DISTRIBUTION_BINS + 1)

    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, DISTRIBUTION_HEIGHT))
    counts, _, _ = axis.hist(dst, bins=bins, color=DISTRIBUTION_COLOR, alpha=0.5, edgecolor="black", linewidth=0.2)

    grid = np.linspace(dst.min(), dst.max(), 1000)
    axis.plot(grid, gaussian_kde(dst)(grid) * len(dst) * (bins[1] - bins[0]), color=DISTRIBUTION_COLOR, linewidth=1)
    axis.axvline(STORM_THRESHOLD, color=THRESHOLD_COLOR, linestyle="--", linewidth=0.8)
    axis.text(STORM_THRESHOLD - 8, counts.max() * 0.52, "Dst \u2264 \u221230 nT", color=THRESHOLD_COLOR, ha="right")

    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_xlabel("Dst (nT)")
    axis.set_ylabel("Frequency")

    figure.tight_layout(pad=0.3)
    save_figure(figure, path)
