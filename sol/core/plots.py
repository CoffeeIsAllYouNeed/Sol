import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .sol import STORM_DST

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "DejaVu Serif",
]
plt.rcParams["mathtext.fontset"] = "stix"

HIGHLIGHT, OTHER = "#a5b4fc", "#b8b8b8"
BAR = 0.8235
STORM_C = "#f4a6a6"
FORECAST_C = {
    (1, 1): "#2e9e4f",
    (0, 1): "#f2a65a",
    (1, 0): "#d7263d",
    (0, 0): "#e6e6e6",
}


def save(fig, path):
    for ext in (".png", ".pdf", ".svg"):
        fig.savefig(str(path) + ext, dpi=300, bbox_inches="tight")


def _bars(items, title, xlabel, err=None, log=False, label=None):
    err = err or {}
    n = len(items)
    names = [m for m, _ in items]
    vals = np.array([v for _, v in items], float)
    errs = np.array([err.get(m, 0.0) for m in names], float)
    fig, ax = plt.subplots(figsize=(13, max(5.2, 0.33 * n + 2.15)))
    colours = [HIGHLIGHT if m.startswith("Sol") else OTHER for m in names]
    ax.barh(range(n), vals, height=BAR, color=colours)
    if errs.any():
        ax.errorbar(
            vals,
            range(n),
            xerr=[np.minimum(errs, vals), errs],
            fmt="none",
            ecolor="black",
            elinewidth=2.4,
            capsize=5,
            capthick=2.4,
        )
    ax.set_yticks(range(n), names, fontsize=19)
    ax.set_ylim(n - 1 + BAR / 2 + 0.35, -BAR / 2 - 0.35)
    ax.tick_params(axis="x", labelsize=19)
    ax.set_xlabel(xlabel, fontsize=19)
    ax.set_title(title, fontsize=25, fontweight="bold")
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1, 1e10)
        ax.set_xticks([10.0**k for k in range(11)])
        for i, v in enumerate(vals):
            ax.text(v * 1.35, i, label(int(v)), va="center", fontsize=19)
    else:
        top = (vals + errs).max()
        ax.set_xlim(0, top * 1.2 if top > 0 else 1.0)
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.text(
                v + e + top * 0.02, i, f"{v:.4f}", va="center", fontsize=19
            )
    fig.tight_layout()
    return fig


def metric_chart(metric, mean, std, xlabel, smallest_on_top=False):
    order = mean[metric].sort_values(ascending=smallest_on_top)
    items = list(order.items())
    title = f"{metric} Comparison of Dst Forecasting Models"
    return _bars(items, title, xlabel, std[metric].to_dict())


def parameter_chart(items):
    def label(v):
        return f"{v:,}" if v < 1e6 else f"{v / 1e6:g} million"

    title = "Parameter Comparison of Dst Forecasting Models"
    xlabel = "Number of Parameters (log scale)"
    return _bars(items, title, xlabel, log=True, label=label)


def correlation_heatmap(corr):
    n = len(corr)
    data = np.ma.masked_array(corr.to_numpy(), np.triu(np.ones((n, n)), 0))
    fig, ax = plt.subplots(figsize=(16, 12))
    im = ax.imshow(data, cmap="coolwarm", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i):
            ax.text(
                j,
                i,
                f"{corr.iat[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(
        im, ax=ax, shrink=0.8, label="Pearson Correlation Coefficient"
    )
    ax.set_title(
        "Feature Correlation Matrix (All Datasets Merged)",
        fontsize=18,
        fontweight="bold",
        pad=20,
    )
    fig.tight_layout()
    return fig


def storm_figure(
    full_x,
    full,
    x_issue,
    x_target,
    res,
    s_th,
    stats,
    half,
    xlabel,
    path,
    state_at_target=False,
    horizon=1,
    launch=None,
    dates=False,
):
    fig, ax = plt.subplots(
        4,
        1,
        figsize=(11, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.1, 1, 0.38], "hspace": 0.32},
    )
    lg = dict(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=10,
        frameon=False,
        borderaxespad=0.1,
    )
    storm_x = np.asarray(full_x)[np.asarray(full["dst"]) <= STORM_DST]

    def shade(a):
        for x in storm_x:
            a.axvspan(x - half, x + half, color=STORM_C, alpha=0.55, lw=0)

    a = ax[0]
    a.plot(full_x, full["bz_gsm"], color="black", lw=1.3)
    a.axhline(0, color="gray", lw=0.6)
    a.set_ylabel("$B_z$ (nT)", fontsize=12)
    a2 = a.twinx()
    a2.plot(full_x, full["speed"], color="#e07b39", lw=1.3)
    a2.set_ylabel("$V$ (km/s)", fontsize=12, color="#e07b39")
    a2.tick_params(axis="y", colors="#e07b39", labelsize=11)
    a.legend(
        [Line2D([], [], color="black"), Line2D([], [], color="#e07b39")],
        ["IMF $B_z$ (GSM)", "Solar wind speed $V$"],
        ncol=2,
        **lg,
    )

    a = ax[1]
    shade(a)
    a.plot(full_x, full["dst"], color="black", lw=1.5)
    a.axhline(STORM_DST, color="red", ls="--", lw=1.2)
    a.set_ylabel("Dst (nT)", fontsize=12)
    a.legend(
        [
            Line2D([], [], color="black"),
            Line2D([], [], color="red", ls="--"),
            Patch(color=STORM_C, alpha=0.55),
        ],
        ["Observed Dst", "Storm threshold ($-50$ nT)", "Storm hours"],
        ncol=3,
        **lg,
    )

    a = ax[2]
    shade(a)
    a.plot(
        x_target if state_at_target else x_issue,
        res["S"],
        color="#3b4cc0",
        lw=1.6,
    )
    a.axhline(s_th, color="#e07b39", ls="--", lw=1.2)
    a.set_ylabel(
        "Storm state $S$" if state_at_target else "Storm state $S(t)$",
        fontsize=12,
    )
    lab = (
        f"Sol storm state, computed {horizon} h earlier"
        if state_at_target
        else "Sol storm state $S(t)$"
    )
    a.legend(
        [
            Line2D([], [], color="#3b4cc0"),
            Line2D([], [], color="#e07b39", ls="--"),
        ],
        [lab, rf"Alert threshold $S_{{\mathrm{{th}}}}={s_th:.2f}$"],
        ncol=2,
        **lg,
    )

    a = ax[3]
    xt = list(x_target)
    st = list(res["storm"])
    al = list(res["alert"])
    for x, y, p in zip(xt, st, al):
        a.axvspan(x - half, x + half, color=FORECAST_C[(int(y), int(p))], lw=0)
    a.set_yticks([])
    a.set_ylabel("Forecast", fontsize=12)
    a.legend(
        [Patch(color=c) for c in ("#2e9e4f", "#f2a65a", "#d7263d", "#e6e6e6")],
        [
            f"Storm forecast correctly ({stats['TP']} h)",
            f"False alarm ({stats['FP']} h)",
            f"Missed storm ({stats['FN']} h)",
            f"Quiet, no alert ({stats['TN']} h)",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.7),
        ncol=4,
        fontsize=10,
        frameon=False,
    )

    for a_, lab in zip(ax, "abcd"):
        if launch is not None:
            a_.axvline(launch, color="dimgray", lw=1, ls=":")
        a_.text(
            -0.07,
            1.02,
            f"({lab})",
            transform=a_.transAxes,
            fontsize=12,
            fontweight="bold",
            va="bottom",
        )
        a_.tick_params(labelsize=11)
    if launch is not None:
        ax[0].text(
            launch,
            ax[0].get_ylim()[0],
            " Starlink launch",
            va="bottom",
            fontsize=10,
            color="dimgray",
        )
    if dates:
        ax[3].xaxis.set_major_locator(mdates.DayLocator())
        ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax[3].set_xlim(min(full_x), max(max(full_x), max(xt)) + half)
    ax[3].set_xlabel(xlabel, fontsize=12)
    save(fig, path)
    return fig
