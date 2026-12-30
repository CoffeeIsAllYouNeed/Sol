import pandas as pd

FILL_LIMITS = {
    "bt": 999,
    "bx_gsm": 999,
    "by_gsm": 999,
    "bz_gsm": 999,
    "speed": 9999,
    "dst": 99999,
}


def remove_fill_values(
        data: pd.DataFrame
    ) -> pd.DataFrame:

    data = data.copy()

    for column, limit in FILL_LIMITS.items():
        data[column] = data[column].mask(data[column].abs() >= limit)

    return data
