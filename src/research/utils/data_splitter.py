import pandas as pd

TUNE_FRACTION = 0.7
VALIDATION_FRACTION = 0.2


def split_data(
        data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    data = data.sort_values("timedelta", key=pd.to_timedelta).reset_index(drop=True)
    tune_end = int(len(data) * TUNE_FRACTION)
    validation_end = int(len(data) * (TUNE_FRACTION + VALIDATION_FRACTION))

    tune_data = data.iloc[:tune_end].reset_index(drop=True)
    validation_data = data.iloc[tune_end:validation_end].reset_index(drop=True)
    holdout_data = data.iloc[validation_end:].reset_index(drop=True)

    return tune_data, validation_data, holdout_data
