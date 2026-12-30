import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def fillna_features(X, features=None, interpolate=True):
    if features is None:
        features = X.columns
    for feature, values in X[features].items():
        if is_numeric_dtype(values) and values.isna().any():
            values = values.interpolate() if interpolate else values.ffill()
            values = values.bfill()
            X[feature] = values
    return X


def create_target(dst_values):
    target = dst_values.loc[:, ["period", "timedelta"]].reset_index(drop=True)
    target["t0"] = dst_values["dst"].values
    target["t1"] = target.groupby("period")["t0"].shift(-1).fillna(-12)
    return target


def merge_daily(data, other):
    data.loc[:, "day"] = data["timedelta"].dt.days
    other.loc[:, "day"] = other["timedelta"].dt.days
    other.drop_duplicates(subset=["period", "day"], inplace=True)
    data = data.merge(other.drop("timedelta", axis=1), on=["period", "day"], how="left")
    data = fillna_features(data, features=other.columns, interpolate=False)
    data.drop("day", inplace=True, axis=1)
    other.drop("day", inplace=True, axis=1)
    return data


def stl_preprocessing(data):
    to_drop = ["gse_x_dscovr", "gse_y_dscovr", "gse_z_dscovr"]
    data.drop(to_drop, inplace=True, axis=1)
    working_features = ["gse_x_ace", "gse_y_ace", "gse_z_ace"]
    period_data = data.groupby("period")
    for feature in working_features:
        direction = period_data[feature].diff().fillna(0)
        data.loc[:, f"{feature}_direction"] = np.clip(direction, -1, 1)
    return data
