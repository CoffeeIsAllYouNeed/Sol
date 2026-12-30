import numpy as np


def evaluate_forecast(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> dict[str, float]:

    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)

    tp = int(np.sum(y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))

    recall = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp + fn + fp else 0.0

    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": recall, "f2": f2}
