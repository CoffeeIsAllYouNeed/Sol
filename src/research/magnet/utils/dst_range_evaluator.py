import numpy as np
import pandas as pd

DST_RANGES = [
    (-50.0, -30.0, "\u221250 < Dst \u2264 \u221230"),
    (-100.0, -50.0, "\u2212100 < Dst \u2264 \u221250"),
    (-200.0, -100.0, "\u2212200 < Dst \u2264 \u2212100"),
    (-350.0, -200.0, "\u2212350 < Dst \u2264 \u2212200"),
    (-np.inf, -350.0, "Dst \u2264 \u2212350"),
]


def evaluate_dst_ranges(
        dst: np.ndarray,
        y_pred: np.ndarray
    ) -> pd.DataFrame:

    dst = np.asarray(dst, dtype=float)
    y_pred = np.asarray(y_pred).astype(bool)
    rows = []

    for lower, upper, label in DST_RANGES:
        hours = (dst > lower) & (dst <= upper)
        storm_hours = int(hours.sum())
        recall = float(y_pred[hours].mean()) if storm_hours else np.nan
        rows.append({"dst_range": label, "storm_hours": storm_hours, "recall": recall})

    return pd.DataFrame(rows)
