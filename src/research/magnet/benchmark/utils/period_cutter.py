import pandas as pd

TUNE_PERCENT = 70
VALIDATION_PERCENT = 20


def cut_period(
        dst_labels: pd.DataFrame,
        period: str
    ) -> tuple[pd.Timedelta, pd.Timedelta]:

    hours = dst_labels[dst_labels.index.get_level_values("period") == period]
    hours = hours.index.get_level_values("timedelta").sort_values()
    tune_end = len(hours) * TUNE_PERCENT // 100
    validation_end = len(hours) * (TUNE_PERCENT + VALIDATION_PERCENT) // 100

    return hours[tune_end - 1], hours[validation_end - 1]


def split_rows(
        data: pd.DataFrame,
        tune_end: pd.Timedelta,
        validation_end: pd.Timedelta
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

    time = data.index.get_level_values("timedelta")
    tune_data = data[time <= tune_end]
    validation_data = data[(time > tune_end) & (time <= validation_end)]

    return tune_data, validation_data


def slice_minutes(
        data: pd.DataFrame,
        end: pd.Timedelta
    ) -> pd.DataFrame:

    time = data.index.get_level_values("timedelta")
    return data[time < end + pd.Timedelta(hours=1)]
