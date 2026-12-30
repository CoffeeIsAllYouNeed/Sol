import pandas as pd

from .constants import STORM_THRESHOLD

DST_COLUMN_NAME = ["dst"]


def categorize_dst(data: pd.DataFrame) -> pd.DataFrame: 
    data = data.copy()
    data[DST_COLUMN_NAME] = (data[DATA_COLUMN_NAME] <= STORM_THRESHOLD).astype(int)
    return data
