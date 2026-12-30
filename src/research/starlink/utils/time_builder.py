import pandas as pd


def build_time(
        data: pd.DataFrame
    ) -> pd.DataFrame:

    data = data.copy()
    data["time"] = (
        pd.to_datetime(data["year"].astype(str), format="%Y")
        + pd.to_timedelta(data["doy"] - 1, unit="D")
        + pd.to_timedelta(data["hour"], unit="h")
    )
    data["timedelta"] = data["time"] - data["time"].iloc[0]

    return data
