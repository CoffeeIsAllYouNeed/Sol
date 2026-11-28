import importlib
import platform

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from .models import CLASSIFIERS, METRICS, SOL

ORDER = [SOL, *CLASSIFIERS]


def present(res):
    return [m for m in ORDER if m in set(res["Model"])]


def summary(res):
    order = present(res)
    g = res.groupby("Model")[METRICS]
    mean, std = g.mean().loc[order], g.std().fillna(0.0).loc[order]
    table = pd.DataFrame(index=order)
    for m in METRICS:
        table[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(mean[m], std[m])]
    table.index.name = "Model"
    return mean, std, table


def per_seed(res, metric):
    tbl = res.pivot(index="Model", columns="Seed", values=metric)
    return tbl.loc[present(res)].round(4)


def comparison(mean):
    base = mean.drop(index=SOL)
    sol = mean.loc[SOL]
    rows = []
    for m in ("F1-Score", "Recall", "Precision", "Accuracy"):
        best = base[m].idxmax()
        gain = 100 * (sol[m] / base.loc[best, m] - 1)
        rows.append([m, sol[m], best, base.loc[best, m], f"{gain:+.1f}%"])
    rf = "Random Forest"
    speed = base.loc[rf, "Avg. Run Time"] / sol["Avg. Run Time"]
    rows.append(
        [
            "Avg. Run Time",
            sol["Avg. Run Time"],
            rf,
            base.loc[rf, "Avg. Run Time"],
            f"{speed:.1f}x faster",
        ]
    )
    small = base["Avg. Space"].idxmin()
    cut = 100 * (1 - sol["Avg. Space"] / base.loc[small, "Avg. Space"])
    rows.append(
        [
            "Avg. Space",
            sol["Avg. Space"],
            small,
            base.loc[small, "Avg. Space"],
            f"{cut:.1f}% smaller",
        ]
    )
    cols = ["Metric", "Sol", "Compared with", "Value", "Difference"]
    out = pd.DataFrame(rows, columns=cols)
    out["Sol"] = out["Sol"].map("{:.4f}".format)
    out["Value"] = out["Value"].map("{:.4f}".format)
    return out


def versus(mean, other="Random Forest"):
    rows = []
    for m in METRICS:
        a, b = mean.loc[SOL, m], mean.loc[other, m]
        if m in ("Avg. Run Time", "Avg. Space"):
            diff = f"{b / a:.1f}x lower"
        else:
            diff = f"{100 * (a / b - 1):+.1f}%"
        rows.append([m, f"{a:.4f}", f"{b:.4f}", diff])
    return pd.DataFrame(rows, columns=["Metric", "Sol", other, "Difference"])


def wilcoxon_test(res, metric="F1-Score", other="Random Forest"):
    a = res[res["Model"] == SOL].sort_values("Seed")[metric].to_numpy()
    b = res[res["Model"] == other].sort_values("Seed")[metric].to_numpy()
    d = a - b
    nz = d[d != 0]
    ranks = rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    p = float(wilcoxon(a, b).pvalue)
    return w_plus, p


def versions():
    rows = [("Python", platform.python_version())]
    for mod in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "optuna",
        "matplotlib",
    ):
        rows.append((mod, importlib.import_module(mod).__version__))
    return pd.DataFrame(rows, columns=["Library", "Version"])
