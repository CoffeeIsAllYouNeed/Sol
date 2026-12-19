import time
import tracemalloc

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import auc, roc_curve

from .model_train import SOL, split_data, tune_models
from .preprocess import FEATURES, THRESHOLD, add_target
from .sol_code.sol import Sol

FONT = "Times New Roman" if "Times New Roman" in {
    f.name for f in font_manager.fontManager.ttflist} else "Liberation Serif"
plt.rcParams.update({"font.family": "serif", "font.serif": [FONT],
                     "font.size": 10, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})
W, BAR, WARMUP = 238.25 / 72.27, 0.1571, 24
LIGHT, DARK, STORM, LIMIT = "#a5b4fc", "#818cf8", "#fecdd3", "#fb7185"
OUTCOME = {"Storm forecast": "#34d399", "False alarm": "#fcd34d",
           "Missed storm": "#60a5fa", "Quiet": "#e2e8f0"}
SHORT = {"Quadratic Discriminant Analysis": "QDA",
         "Linear Discriminant Analysis": "LDA",
         "Support Vector Machine": "SVM", "Histogram Gradient Boosting": "HGB",
         "Bernoulli Naive Bayes": "BNB", "K-Nearest Neighbors": "KNN",
         "Radius Neighbors": "Radius Neigh.", "Gradient Boosting":
         "Grad. Boosting", "Logistic Regression": "Logistic Reg.",
         "Sol Algorithm": "Sol"}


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
    return {"FLOPs per hourly forecast": 19,
            "Time per hourly forecast (s)": scalar, "Private hours": n,
            "Time for all private hours (s)":
                (time.perf_counter() - t0) / repeats,
            "Peak memory (bytes)": peak}


def save(fig, path):
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=200)
    plt.close(fig)


def draw_bars(private, public, column, xlabel, path, ascending=False,
              log=False, integer=False, xmax=None):
    models = "Sol Algorithm" in private.index
    private, public = private.rename(index=SHORT), public.rename(index=SHORT)
    order = private[column].sort_values(ascending=ascending).index
    height = 7.0 if models else 2.2
    while True:
        fig, ax = plt.subplots(figsize=(W, height))
        y, h = np.arange(len(order)), 0.42
        for shift, data, dark in ((-h / 2, private, True),
                                  (h / 2, public, False)):
            v = data.loc[order, column].to_numpy()
            e = data.loc[order, f"{column} std"].fillna(0).to_numpy()
            colors = [(DARK if dark else LIGHT) if m == "Sol" or not models
                      else ("#64748b" if dark else "#94a3b8") for m in order]
            ax.barh(y + shift, v, height=h, color=colors, linewidth=0,
                    **({"xerr": [np.minimum(e, v * 0.999) if log else e, e],
                        "error_kw": {"ecolor": "black",
                                     "elinewidth": 0.6 if models else 0.8,
                                     "capsize": 1.5 if models else 2}}
                       if e.any() else {}))
            for k, (a, b) in enumerate(zip(v, e)):
                text = (next((f"{a / d:.1f}{s}" for d, s in ((1e9, "G"),
                        (1e6, "M"), (1e3, "K")) if a >= d), f"{a:.0f}")
                        if integer else f"{a:.3f}")
                ax.annotate(text, (a + b, k + shift),
                            xytext=(2 if models else 4, 0),
                            textcoords="offset points", va="center")
        ax.set_yticks(y, order)
        ax.set_ylim(len(order) - 0.45, -0.55)
        if not models:
            ax.set_xlim(0, xmax)
        elif log:
            ax.set_xscale("log")
            ax.set_xlim(*((50, 1e11) if integer else (2e-4, 1e3)))
            ax.set_xticks([1e2, 1e4, 1e6, 1e8, 1e10] if integer
                          else [1e-3, 1e-1, 1e1])
        else:
            ax.set_xlim(0, 1.1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0],
                          ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_xlabel(xlabel)
        blank = lambda t: Line2D([], [], linestyle="none", label=t)
        ax.legend(handles=[blank("Public:"), blank("Private:"),
                           Patch(color=LIGHT, label="Sol"),
                           Patch(color=DARK, label="Sol"),
                           Patch(color="#94a3b8", label="Others"),
                           Patch(color="#64748b", label="Others")] if models
                  else [Patch(color=LIGHT, label="Public data"),
                        Patch(color=DARK, label="Private data")],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=3 if models else 2, frameon=False,
                  **({"handlelength": 1.2, "handletextpad": 0.3,
                      "columnspacing": 0.8, "borderaxespad": 0.2,
                      "labelspacing": 0.2} if models else
                     {"handlelength": 1.4, "handletextpad": 0.4,
                      "columnspacing": 1.2, "borderaxespad": 0.3}))
        fig.tight_layout(pad=0.2)
        fig.canvas.draw()
        bar = ax.patches[0].get_window_extent().height / fig.dpi
        if abs(bar - BAR) <= 0.002:
            return save(fig, path)
        plt.close(fig)
        height += (BAR - bar) / bar * height * 0.9


def draw_confusion(c, path):
    n = sum(c[k] for k in ("TP", "FP", "FN", "TN"))
    fig, ax = plt.subplots(figsize=(237.36 / 72, 187.2 / 72))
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


def draw_roc(states, params, path):
    fig, ax = plt.subplots(figsize=(237.36 / 72, 216 / 72))
    areas = {}
    for s, color in zip(sorted(params), ("#a5b4fc", "#6366f1", "#4338ca")):
        y, d = (np.concatenate([x[k][x[0].index >= WARMUP] if k else
                                x[0]["storm"][x[0].index >= WARMUP]
                                for (a, _), x in states.items() if a == s])
                for k in (0, 1))
        fpr, tpr, _ = roc_curve(y, d)
        areas[s] = auc(fpr, tpr)
        point = score(y, d >= params[s]["d_th"])
        ax.plot(fpr, tpr, color=color, lw=1.4,
                label=f"{s.replace('_', ' ')} (AUC {areas[s]:.2f})")
        ax.plot(point["False alarm rate"], point["Recall"], "o",
                color="black", ms=3.5, zorder=3)
    ax.set(xlabel="False alarm rate", ylabel="Recall", xlim=(0, 1),
           ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout(pad=0.3)
    save(fig, path)
    return areas


def draw_horizon(table, path):
    fig, ax = plt.subplots(figsize=(W, 2.4))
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


def draw_timeline(times, dst, d, d_th, storm, forecast, path, size,
                  labels, launch=None, fontsize=10):
    case = launch is not None
    fig, axes = plt.subplots(3, 1, figsize=(W, size[0]), sharex=True,
                             gridspec_kw={"height_ratios": size[1],
                                          "hspace": size[2]})
    half = pd.Timedelta(minutes=30) if case else 0.5
    masks = dict(zip(OUTCOME, (storm & forecast, ~storm & forecast,
                               storm & ~forecast, ~storm & ~forecast)))
    for ax in axes:
        for key, mask in masks.items():
            for t in times[mask & (storm if ax is not axes[2] else True)]:
                ax.axvspan(t - half, t + half, lw=0, color=STORM
                           if ax is not axes[2] else OUTCOME[key])
        if case:
            ax.axvline(launch, color="0.35", ls=":", lw=0.8)
    lines = [axes[0].plot(*dst, color="black", lw=0.8, label="Observed Dst")[0],
             axes[0].axhline(THRESHOLD, color=LIMIT, ls="--", lw=0.8,
                             label=labels[0])]
    axes[1].plot(*d, color="#3730a3", lw=0.8, label=labels[1])
    axes[1].axhline(d_th, color="#f59e0b", ls="--", lw=0.8,
                    label=f"$D_{{\\mathrm{{th}}}}$ = {d_th:.2f}")
    axes[0].set_ylabel("Dst (nT)")
    axes[1].set_ylabel("$D(t)$")
    axes[2].set(yticks=[], ylabel="Forecast", xlabel=labels[2],
                xlim=(times.min() if case else dst[0].min(), times.max()))
    where = ({"loc": "lower right", "bbox_to_anchor": (1, 1),
              "borderaxespad": 0.1, "ncol": 2} if case else
             {"loc": "lower center", "bbox_to_anchor": (0.5, 1.0)})
    axes[0].legend(handles=lines + [Patch(color=STORM, label="Storm hours")],
                   frameon=False, fontsize=fontsize, handlelength=1.0,
                   columnspacing=0.6, **({**where, "handletextpad": 0.4,
                                          "labelspacing": 0.15} if case
                                         else {**where, "ncol": 3}))
    axes[1].legend(frameon=False, fontsize=fontsize,
                   **({**where, "handlelength": 1.2, "columnspacing": 0.8}
                      if case else {**where, "ncol": 2}))
    counts = {k: int(m.sum()) for k, m in masks.items()}
    fig.legend(handles=[Patch(color=OUTCOME[k], label=f"{k} ({v} h)")
                        for k, v in counts.items()], loc="lower center",
               ncol=2, frameon=False, fontsize=fontsize, handlelength=1.0,
               columnspacing=0.6, **({"handletextpad": 0.4,
                                      "bbox_to_anchor": (0.5, 0)} if case
                                     else {}))
    if case:
        axes[0].text(launch + pd.Timedelta(hours=2), 0.80, "Launch",
                     va="bottom", transform=axes[0].get_xaxis_transform())
        axes[2].xaxis.set_major_locator(mdates.DayLocator())
        axes[2].xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: str(mdates.num2date(x).day)))
        for i, ax in enumerate(axes):
            ax.text(-0.2, 1.04, f"({'abc'[i]})", transform=ax.transAxes,
                    fontweight="bold", va="bottom")
    fig.subplots_adjust(left=0.17, right=0.95 if case else 0.97, top=0.93,
                        bottom=0.2)
    save(fig, path)
    return counts


def draw_storm(states, params, path, target=-150):
    found = []
    for (_, t), (rows, _) in states.items():
        dst = rows["dst"].to_numpy()
        quiet = np.flatnonzero(dst > THRESHOLD)
        found += [(abs(dst[i] - target), t, i) for i in
                  np.flatnonzero((dst <= -100) & (dst >= -200))
                  if 96 <= i <= len(dst) - 96 and (quiet < i).any()
                  and (quiet > i).any() and dst[quiet[quiet < i][-1] + 1:
                                               quiet[quiet > i][0]].min()
                  == dst[i]]
    found = found or [(0, t, 96 + int(np.argmin(r["dst"].to_numpy()[96:-96])))
                      for (_, t), (r, _) in states.items() if len(r) > 192]
    _, test, i = min(found, key=lambda f: f[0])
    source = max((s for s, t in states if t == test), key=lambda s: score(
        states[s, test][0]["storm"][WARMUP:],
        states[s, test][1][WARMUP:] >= params[s]["d_th"])["F2"])
    rows, d = states[source, test]
    hours = ((rows["timedelta"] - rows["timedelta"][i]).dt.total_seconds()
             / 3600).to_numpy()
    win = np.abs(hours) <= 72
    counts = draw_timeline(
        hours[win] + 1, (hours[win], rows["dst"].to_numpy()[win]),
        (hours[win] + 1, d[win]),
        params[source]["d_th"], rows["storm"].to_numpy()[win].astype(bool),
        d[win] >= params[source]["d_th"], path, (4.6, [1.2, 1.2, 0.35], 0.6),
        (f"−{abs(THRESHOLD)} nT", "$D(t)$", "Hours from Dst minimum"),
        fontsize=9)
    return {"Test": test, "Train": source, "Minimum Dst (nT)":
            float(rows["dst"][i]), **counts}


def draw_case(case, wind, forecast, d, d_th, launch, path, horizon=24):
    view = pd.DataFrame({"time": pd.date_range(case["time"].min().normalize(),
                                               case["time"].max(), freq="h")})
    truth = case.set_index("time")["dst"]
    issued = pd.DataFrame({"time": wind["time"] + pd.Timedelta(hours=horizon),
                           "d": d, "forecast": np.asarray(forecast, bool)})
    issued = issued[issued["time"].isin(truth.dropna().index)]
    view = view.merge(issued, on="time", how="left")
    known = view["forecast"].notna()
    storm = (view["time"].map(truth) <= THRESHOLD) & known
    counts = draw_timeline(
        view["time"][known].reset_index(drop=True),
        (view["time"], view["time"].map(truth)),
        (view["time"], view["d"].interpolate(limit=1, limit_area="inside")),
        d_th, storm[known].to_numpy(),
        view["forecast"][known].astype(bool).to_numpy(), path,
        (5.0, [1.15, 1.15, 0.4], 0.7),
        (f"Threshold (−{abs(THRESHOLD)} nT)", "Sol disturbance $D(t)$",
         f"Day of {issued['time'].min():%B %Y} (UTC)"), launch)
    return counts
