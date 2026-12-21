import time
import tracemalloc

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .model_train import SOL, split_data, tune_models, tune_threshold
from .preprocess import FEATURES, THRESHOLD, add_target
from .sol_code.sol import Sol

FONT = "Times New Roman" if "Times New Roman" in {
    f.name for f in font_manager.fontManager.ttflist} else "Liberation Serif"
plt.rcParams.update({"font.family": "serif", "font.serif": [FONT],
                     "font.size": 10, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})
W, WIDE, WARMUP = 238.25 / 72.27, 494.5 / 72, 24
LIGHT, DARK, STORM, LIMIT = "#a5b4fc", "#818cf8", "#fecdd3", "#4b5563"
OUTCOME = {"Storm forecast": "#34d399", "Missed storm": STORM,
           "False alarm": "#fcd34d", "Quiet": "#e2e8f0"}


def score(y=None, a=None, c=None):
    if c is None:
        y, a = np.asarray(y, bool), np.asarray(a, bool)
        c = {"TP": int((y & a).sum()), "FP": int((~y & a).sum()),
             "FN": int((y & ~a).sum()), "TN": int((~y & ~a).sum())}
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    n, r = tp + fp + fn + tn, tp / max(tp + fn, 1)
    e, far = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / max(n, 1), \
        fp / max(fp + tn, 1)
    return {**c, "Recall": r, "Precision": tp / max(tp + fp, 1),
            "F2": 5 * tp / max(5 * tp + 4 * fn + fp, 1),
            "False alarm rate": far, "TSS": r - far,
            "HSS": (tp + tn - e) / (n - e) if n - e else 0.0}


def evaluate(public, private, horizon, trials=1000, params=None):
    split = split_data(add_target(public, horizon), "period")
    tests = {t: r.reset_index(drop=True) for t, r in
             add_target(private, horizon).groupby("period")}
    params, seconds, pairs, states = params or {}, {}, [], {}
    for s, part in split.groupby("period"):
        part = part.reset_index(drop=True)
        if s not in params:
            t0 = time.perf_counter()
            params[s] = tune_models(part, None, [SOL], trials)[SOL]
            seconds[s] = time.perf_counter() - t0
        model = Sol(*(params[s][k] for k in ("i1", "i2", "tau", "d_th")))
        model.fit(part[part["split"] == "train"])
        rows = part[part["split"] != "test"]
        val = (rows["split"] == "val").to_numpy()
        model.d_th = params[s]["d_th"] = tune_threshold(
            np.asarray(model.predict(rows)[1])[val], rows["storm"][val],
            rows["target"][val])
        params[s].update(s1_max=model.s1_max, s2_max=model.s2_max)
        for t, rows in tests.items():
            a, d = model.predict(rows)
            keep = rows.index >= WARMUP
            states[s, t] = rows, np.asarray(d)
            pairs.append({"Train": s, "Test": t, **score(
                rows["storm"][keep], np.asarray(a)[keep])})
    return params, seconds, pairs, states


def run_horizons(public, private, horizons, trials=1000):
    rows, first = [], None
    for n in horizons:
        params, seconds, pairs, states = evaluate(public, private, n, trials)
        first = first or (params, seconds, pairs, states)
        rows.append({"N": n, **pd.DataFrame(pairs).mean(numeric_only=True)
                     .drop(["TP", "FP", "FN", "TN"]).to_dict(),
                     **{f"{s} {k}": v for s, p in params.items()
                        for k, v in p.items()}})
        print(f"N={n:2d}  recall {rows[-1]['Recall']:.4f}  "
              f"F2 {rows[-1]['F2']:.4f}", flush=True)
    return pd.DataFrame(rows), first


def compute(rows, p, repeats=100):
    v, bz, bt, th = (rows[c].to_numpy() for c in FEATURES)
    model, state, n = Sol(p["i1"], p["i2"], p["tau"], p["d_th"]), 0.0, \
        len(rows)
    model.s1_max, model.s2_max, decay = p["s1_max"], p["s2_max"], \
        np.exp(-1 / p["tau"])
    t0 = time.perf_counter()
    for k in range(n):
        v2 = v[k] * v[k]
        state = (p["i1"] * v2 * (-bz[k] if bz[k] < 0 else 0.0) / p["s1_max"]
                 + p["i2"] * v2 * v2 * (bt[k] * np.sin(
                     th[k] * 0.017453292519943295)) ** 2 / p["s2_max"]
                 + decay * state)
        _ = state >= p["d_th"]
    scalar = (time.perf_counter() - t0) / n
    tracemalloc.start()
    model.predict(rows)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.predict(rows)
    return {"FLOPs per hourly forecast": count_flops(rows, p),
            "Time per hourly forecast (s)": scalar, "Private hours": n,
            "Time for all private hours (s)":
                (time.perf_counter() - t0) / repeats,
            "Peak memory (bytes)": peak}


def count_flops(rows, p, n=1000):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    skip = {"detach", "clone", "copy_", "empty", "zeros", "lift_fresh",
            "_to_copy", "select", "slice", "view", "alias", "unsqueeze",
            "squeeze", "t", "expand", "stack", "cat", "item",
            "_local_scalar_dense"}

    class CountOps(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.total = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func.overloadpacket.__name__ not in skip:
                self.total += out.numel() if isinstance(out, torch.Tensor) \
                    else 1
            return out

    v, bz, bt, th = (torch.tensor(rows[c].to_numpy()[:n], dtype=torch.float64)
                     for c in FEATURES)
    decay, state = np.exp(-1 / p["tau"]), torch.zeros((), dtype=torch.float64)
    counter = CountOps()
    with counter:
        for k in range(len(v)):
            t1 = v[k] * v[k] * torch.clamp_min(-bz[k], 0.0)
            t2 = torch.pow(v[k] * v[k] * bt[k] * torch.sin(
                th[k] * np.pi / 180.0), 2)
            state = (p["i1"] * t1 / p["s1_max"] + p["i2"] * t2 / p["s2_max"]
                     + decay * state)
            _ = state >= p["d_th"]
    return round(counter.total / len(v))


def save(fig, path):
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=200)
    plt.close(fig)


def draw_confusion(c, path):
    n = sum(c[k] for k in ("TP", "FP", "FN", "TN"))
    fig, ax = plt.subplots(figsize=(W, 165 / 72))
    for k, x, y, color in (("TP", 0, 1, DARK), ("FP", 1, 1, LIGHT),
                           ("FN", 0, 0, LIGHT), ("TN", 1, 0, "#e0e7ff")):
        ax.add_patch(Rectangle((x + 0.02, y + 0.02), 0.96, 0.96, color=color,
                               lw=0))
        ax.text(x + 0.5, y + 0.5, f"{k}\n{c[k]:,}\n({100 * c[k] / n:.2f}%)",
                ha="center", va="center", linespacing=1.15)
    ax.set(xlim=(0, 2), ylim=(0, 2), aspect="equal", xlabel="Observed",
           ylabel="Sol forecast")
    ax.set_xticks([0.5, 1.5], ["Storm", "No storm"])
    ax.set_yticks([1.5, 0.5], ["Storm", "No storm"])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, path)


def draw_horizon(table, path):
    fig, ax = plt.subplots(figsize=(W, 140 / 72))
    for col, color, marker, label in (("Recall", "#4338ca", "o", "Recall"),
                                      ("F2", "#6366f1", "s", "F$_2$ score")):
        ax.plot(table["N"], table[col], color=color, lw=1.6, marker=marker,
                ms=3, label=label)
    ax.set(xlabel="Forecast horizon N (h)", ylabel="Score", ylim=(0, 1),
           xticks=[1, 3, 6, 9, 12, 15, 18, 21, 24])
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(loc="lower left", frameon=False, ncol=2)
    fig.tight_layout(pad=0.3)
    save(fig, path)


def draw_spans(ax, times, mask, color):
    hours = pd.Series(times[mask]).reset_index(drop=True)
    half = pd.Timedelta(minutes=30)
    for _, run in hours.groupby(
            (hours.diff() > pd.Timedelta(hours=1)).cumsum()):
        ax.axvspan(run.iloc[0] - half, run.iloc[-1] + half, color=color, lw=0)


def draw_case(case, wind, forecast, d, d_th, path, horizon=24):
    truth = case.set_index("time")["dst"].dropna()
    issued = pd.DataFrame({"time": wind["time"] + pd.Timedelta(hours=horizon),
                           "d": d, "forecast": np.asarray(forecast, bool)})
    issued = issued[issued["time"].isin(truth.index)]
    view = pd.DataFrame({"time": pd.date_range(issued["time"].min(),
                                               issued["time"].max(), freq="h")})
    view = view[view["time"].isin(truth.index)].merge(
        issued, on="time", how="left").reset_index(drop=True)
    times, dst = view["time"], view["time"].map(truth).to_numpy()
    alert = view["forecast"].fillna(False).astype(bool).to_numpy()
    storm = dst <= THRESHOLD
    masks = dict(zip(OUTCOME, (storm & alert, storm & ~alert, ~storm & alert,
                               ~storm & ~alert)))
    fig = plt.figure(figsize=(WIDE, 226 / 72))
    axes = [fig.add_axes([75 / 494.5, 1 - b / 226, 410 / 494.5, (b - t) / 226])
            for t, b in ((16, 72), (94, 150), (172, 196))]
    for ax in axes[:2]:
        draw_spans(ax, times, storm, STORM)
    for key, mask in masks.items():
        draw_spans(axes[2], times, mask, OUTCOME[key])
    lines = [axes[0].plot(times, dst, color="black", lw=0.8,
                          label="Observed Dst")[0],
             axes[0].axhline(THRESHOLD, color=LIMIT, ls="--", lw=0.8,
                             label=f"Threshold (−{abs(THRESHOLD)} nT)")]
    axes[1].plot(times, view["d"].interpolate(limit=1, limit_area="inside"),
                 color="black", lw=0.8, label="Sol disturbance $D(t)$")
    axes[1].axhline(d_th, color=LIMIT, ls="--", lw=0.8,
                    label=f"$D_{{\\mathrm{{th}}}}$ = {d_th:.2f}")
    above = {"loc": "lower right", "bbox_to_anchor": (1, 1), "frameon": False,
             "borderaxespad": 0.1, "handlelength": 1.0, "handletextpad": 0.4,
             "columnspacing": 0.8}
    axes[0].legend(handles=lines + [Patch(color=STORM, label="Storm hours")],
                   ncol=3, **above)
    axes[1].legend(ncol=2, **above)
    counts = {k: int(m.sum()) for k, m in masks.items()}
    axes[2].legend(handles=[Patch(color=OUTCOME[k], label=f"{k} ({v} h)")
                            for k, v in counts.items()], ncol=4, **above)
    axes[0].set_yticks([0, THRESHOLD])
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=2))
    axes[0].set_ylabel("Dst (nT)")
    axes[1].set_ylabel("$D(t)$")
    axes[2].set(yticks=[], ylabel="Forecast",
                xlabel=f"Day of {times.min():%B %Y} (UTC)")
    for i, ax in enumerate(axes):
        ax.set_xlim(times.min(), times.max())
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: str(mdates.num2date(x).day)))
        ax.tick_params(labelbottom=ax is axes[2])
        ax.yaxis.set_label_coords(-0.075, 0.5)
        ax.text(-0.155, 1.0, f"({'abc'[i]})", transform=ax.transAxes,
                fontweight="bold", va="top")
    save(fig, path)
    return counts
