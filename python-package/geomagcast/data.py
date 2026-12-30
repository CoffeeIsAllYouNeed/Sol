import numpy as np
import pandas as pd

FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]


def calculate_theta(
        data: pd.DataFrame
    ) -> pd.DataFrame:

    data = data.copy()
    data["theta_gsm"] = np.degrees(np.arctan2(data["bz_gsm"], np.hypot(data["bx_gsm"], data["by_gsm"])))
    return data


def check_features(
        data: pd.DataFrame
    ) -> pd.DataFrame:

    if "theta_gsm" not in data and {"bx_gsm", "by_gsm", "bz_gsm"} <= set(data.columns):
        data = calculate_theta(data)

    missing = [feature for feature in FEATURES if feature not in data]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    return data.reset_index(drop=True)
