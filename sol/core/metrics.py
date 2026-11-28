import numpy as np
import pandas as pd


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(y) if len(y) else 0.0
    return dict(
        Accuracy=acc,
        Precision=prec,
        Recall=rec,
        F1=f1,
        TP=tp,
        FP=fp,
        FN=fn,
        TN=tn,
    )


def episodes(storm, hours=None):
    storm = np.asarray(storm)
    runs, start = [], None
    for k in range(len(storm)):
        if (
            start is not None
            and hours is not None
            and k > 0
            and hours[k] - hours[k - 1] != 1
        ):
            runs.append((start, k - 1))
            start = None
        if storm[k] and start is None:
            start = k
        if start is not None and (not storm[k] or k == len(storm) - 1):
            runs.append((start, k if storm[k] else k - 1))
            start = None
    return runs


def metrics_table(stats):
    return pd.DataFrame(
        [
            {"Metric": k, "Value": f"{v:.4f}" if isinstance(v, float) else v}
            for k, v in stats.items()
        ]
    )


def fmt(stats):
    return ", ".join(
        f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
        for k, v in stats.items()
    )
