import pandas as pd

METRICS = ["recall", "f2"]


def aggregate_results(
        results: pd.DataFrame
    ) -> pd.DataFrame:

    summary = results.groupby("model")[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary.reset_index()
