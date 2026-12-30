import pandas as pd

from .constants import STORM_THRESHOLD

DST_COLUMN_NAME = "dst"
STORM_COLUMN_NAME = "storm"


def categorize_dst(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data[STORM_COLUMN_NAME] = (data[DST_COLUMN_NAME] <= STORM_THRESHOLD).astype(int)
    return data
