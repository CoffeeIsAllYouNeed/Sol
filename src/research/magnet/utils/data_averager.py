import pandas as pd

SKIP_FEATURES = ["dst", "period", "timedelta", "source"]


def avg_1h(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["timedelta"] = pd.to_timedelta(data["timedelta"]).dt.floor("h")
    features = data.columns[~data.columns.isin(SKIP_FEATURES)]
    data = data.groupby(["period", "timedelta"], as_index=False)[features].mean()
    return data
