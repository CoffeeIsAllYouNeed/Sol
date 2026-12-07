import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
FORECASTS = {
    (1, 1): ("#2e9e4f", "Storm forecast correctly"),
    (0, 1): ("#f2a65a", "False alarm"),
    (1, 0): ("#d7263d", "Missed storm"),
    (0, 0): ("#e6e6e6", "Quiet, no alert"),
}


def plot_bar(values, title, xlabel, errors=None, log=False, path=None):
    names, vals = list(values), np.array(list(values.values()), dtype=float)
    errs = np.array([(errors or {}).get(m, 0.0) for m in names])
    fig, ax = plt.subplots(figsize=(13, max(5.2, 0.33 * len(names) + 2.15)))
    ax.barh(names, vals, height=0.82, color=[
        "#a5b4fc" if m.startswith("Sol") else "#b8b8b8" for m in names
    ])
    if (errs > 0).any():
        ax.errorbar(vals[errs > 0], np.flatnonzero(errs > 0), fmt="none",
                    xerr=[np.minimum(errs, vals)[errs > 0], errs[errs > 0]],
                    ecolor="black", capsize=5)
    ax.invert_yaxis()
    ax.tick_params(labelsize=19)
    ax.set_xlabel(xlabel, fontsize=19)
    ax.set_title(title, fontsize=25, fontweight="bold")
    top = (vals + errs).max() or 1.0
    if log:
        ax.set(xscale="log", xlim=(None, vals.max() * 30))
    else:
        ax.set_xlim(0, top * 1.2)
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v * 1.35 if log else v + e + top * 0.02, i,
                f"{v:,.0f}" if log else f"{v:.4f}", va="center", fontsize=19)
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig


def plot_time_series(x, df, d, alert, d_th, xlabel, event=None, path=None):
    x, storm, alert = np.asarray(x), df["storm"].to_numpy(), np.asarray(alert)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True, gridspec_kw={
        "height_ratios": [1, 1.1, 1, 0.38], "hspace": 0.32,
    })
    legend = dict(loc="lower right", bbox_to_anchor=(1, 1), fontsize=10,
                  frameon=False)
    width = np.median(np.diff(x)) if len(x) > 1 else 1

    ax[0].plot(x, df["bz_gsm"], "k", lw=1.3, label="IMF $B_z$ (GSM)")
    ax[0].axhline(0, color="gray", lw=0.6)
    speed = ax[0].twinx()
    speed.plot(x, df["speed"], color="#e07b39", lw=1.3,
               label="Solar wind speed $V$")
    speed.set_ylabel("$V$ (km/s)", color="#e07b39")
    (h1, l1), (h2, l2) = [
        a.get_legend_handles_labels() for a in (ax[0], speed)
    ]
    ax[0].legend(h1 + h2, l1 + l2, ncol=2, **legend)

    ax[1].plot(x, df["dst"], "k", lw=1.5, label="Observed Dst")
    ax[1].axhline(-50, color="red", ls="--", lw=1.2,
                  label="Storm threshold ($-50$ nT)")
    ax[2].plot(x, d, color="#3b4cc0", lw=1.6, label="Sol disturbance $D(t)$")
    ax[2].axhline(d_th, color="#e07b39", ls="--", lw=1.2,
                  label=rf"$D_{{\mathrm{{th}}}}={d_th:.2f}$")
    for a, label in zip(ax[1:3], ["Storm hours", None]):
        a.set_ylim(a.get_ylim())
        a.bar(x[df["dst"] <= -50], 1, width, color="#f4a6a6", lw=0, zorder=0,
              transform=a.get_xaxis_transform(), label=label)
    ax[1].legend(ncol=3, **legend)
    ax[2].legend(ncol=2, **legend)

    for (s, a), (colour, label) in FORECASTS.items():
        hit = (storm == s) & (alert == a)
        ax[3].bar(x[hit], 1, width, color=colour, lw=0,
                  label=f"{label} ({hit.sum()} h)")
    ax[3].legend(loc="upper center", bbox_to_anchor=(0.5, -0.7), ncol=4,
                 fontsize=10, frameon=False)

    labels = ["$B_z$ (nT)", "Dst (nT)", "Disturbance $D(t)$", "Forecast"]
    for a, letter, label in zip(ax, "abcd", labels):
        a.set_ylabel(label)
        a.text(-0.07, 1.02, f"({letter})", transform=a.transAxes,
               fontweight="bold", va="bottom")
        if event is not None:
            a.axvline(event[0], color="dimgray", lw=1, ls=":")
    if event is not None:
        ax[0].text(event[0], ax[0].get_ylim()[0], f" {event[1]}", va="bottom")
    if np.issubdtype(x.dtype, np.datetime64):
        ax[3].xaxis.set_major_locator(mdates.DayLocator())
        ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax[3].set(yticks=[], ylim=(0, 1), xlabel=xlabel)
    if path:
        fig.savefig(path)
    return fig
