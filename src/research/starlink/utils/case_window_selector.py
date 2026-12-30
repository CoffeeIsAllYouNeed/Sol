import numpy as np
import pandas as pd

CASE_START = pd.Timestamp("2022-02-03 08:00")
CASE_END = pd.Timestamp("2022-02-05 11:00")
HORIZON = 24


def select_case_window(
        data: pd.DataFrame,
        horizon: int = HORIZON,
        start: pd.Timestamp = CASE_START,
        end: pd.Timestamp = CASE_END
    ) -> np.ndarray:

    target_time = data["time"] + pd.Timedelta(hours=horizon)
    in_window = (target_time >= start) & (target_time < end)

    return (in_window & data["storm"].notna()).to_numpy()
