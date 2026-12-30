import pandas as pd

TUNE_PERCENT = 70
VALIDATION_PERCENT = 20


def split_data(
        data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    data = data.sort_values("timedelta", key=pd.to_timedelta).reset_index(drop=True)
    tune_end = len(data) * TUNE_PERCENT // 100
    validation_end = len(data) * (TUNE_PERCENT + VALIDATION_PERCENT) // 100

    tune_data = data.iloc[:tune_end].reset_index(drop=True)
    validation_data = data.iloc[tune_end:validation_end].reset_index(drop=True)
    holdout_data = data.iloc[validation_end:].reset_index(drop=True)

    return tune_data, validation_data, holdout_data
