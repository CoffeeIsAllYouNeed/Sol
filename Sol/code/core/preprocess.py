from pathlib import Path

import pandas as pd

FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]


def load_data(path, columns=None):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path, usecols=columns)


def handle_missing_values(df, group=None, missing_codes=None):
    df = df.copy()
    for col, code in (missing_codes or {}).items():
        df[col] = df[col].mask(df[col].abs() >= code)
    df[FEATURES] = (df.groupby(group) if group else df)[FEATURES].ffill()
    return df


def drop_empty_rows(df):
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def add_labels(df, group=None, horizon=1):
    df = df.assign(
        target=(df.groupby(group) if group else df)["dst"].shift(-horizon)
    ).dropna(subset=["target"])
    return df.assign(storm=(df["target"] <= -50).astype(int))


class Preprocess:
    def __init__(self, group=None, horizon=1, missing_codes=None):
        self.group, self.horizon = group, horizon
        self.missing_codes = missing_codes

    def preprocess_data(self, df):
        df = handle_missing_values(df, self.group, self.missing_codes)
        return add_labels(
            drop_empty_rows(df), self.group, self.horizon
        ).reset_index(drop=True)
