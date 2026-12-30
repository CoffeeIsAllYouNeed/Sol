import pandas as pd

COUNT_COLUMNS = ["tp", "fn", "fp", "tn"]


def count_confusion(
        results: pd.DataFrame
    ) -> dict[str, float]:

    totals = results[COUNT_COLUMNS].sum()
    tp, fn, fp, tn = (int(totals[column]) for column in COUNT_COLUMNS)

    recall = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp + fn + fp else 0.0

    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": recall, "f2": f2}
