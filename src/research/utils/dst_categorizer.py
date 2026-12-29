import pandas as pd

DST_COLUMN_NAME = ["dst"]
DST_THRESHOLD = -30

def categorize_dst(data: pd.DataFrame) -> pd.DataFrame: 
    data = data.copy()
    data[DST_COLUMN_NAME] = (data[DATA_COLUMN_NAME] <= DST_THRESHOLD).astype(int)
    return data
