import pandas as pd

REQUIRED_FEATURES = ["speed", "bt", "bz_gsm", "theta_gsm", "dst"]

def drop_missing_value(data: pd.DataFrame) -> pd.DataFrame: 
    data = data.copy()
    data = data.dropna(subset=REQUIRED_FEATURES).reset_index(drop=True)
    return data
