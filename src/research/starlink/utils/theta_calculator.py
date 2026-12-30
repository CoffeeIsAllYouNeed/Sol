import numpy as np
import pandas as pd


def calculate_theta(
        data: pd.DataFrame
    ) -> pd.DataFrame:

    data = data.copy()
    data["theta_gsm"] = np.degrees(np.arctan2(data["bz_gsm"], np.hypot(data["bx_gsm"], data["by_gsm"])))

    return data
