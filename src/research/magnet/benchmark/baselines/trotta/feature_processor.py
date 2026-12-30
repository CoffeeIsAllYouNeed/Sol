import numpy as np
import pandas as pd

TRAIN_COLS = ["bt", "density", "speed", "bx_gsm", "by_gsm", "bz_gsm", "smoothed_ssn"]
TRAIN_SHORT = [c for c in TRAIN_COLS if c != "smoothed_ssn"]
NEW_COLS = [c + suffix for suffix in ["_mean", "_std"] for c in TRAIN_SHORT]
MODEL_COLS = NEW_COLS + ["smoothed_ssn"]
EXCLUDE_WINDOW = 60 * 24 * 7


def remove_bad_data(
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    solar["bad_data"] = False
    solar.loc[solar["temperature"] < 1, "bad_data"] = True
    solar.loc[solar["temperature"] < 1, ["temperature", "speed", "density"]] = np.nan
    solar["train_exclude"] = solar["bad_data"].rolling(EXCLUDE_WINDOW, center=False).max()
    return solar


def fill_blanks(
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    solar["month"] = solar["month"].ffill()
    solar["smoothed_ssn"] = solar["smoothed_ssn"].ffill(axis=0).bfill(axis=0)
    roll = solar[TRAIN_SHORT].rolling(window=20, min_periods=5).mean().interpolate("linear", axis=0)
    solar[TRAIN_SHORT] = solar[TRAIN_SHORT].fillna(roll)
    solar[TRAIN_SHORT] = solar[TRAIN_SHORT].ffill(axis=0).bfill(axis=0)
    return solar


def fit_norm(
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    norm_df = solar[TRAIN_COLS].median().to_frame("median")
    norm_df["lq"] = solar[TRAIN_COLS].quantile(0.25)
    norm_df["uq"] = solar[TRAIN_COLS].quantile(0.75)
    norm_df["iqr"] = norm_df["uq"] - norm_df["lq"]
    return norm_df


def interpolate_target(
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    solar["dst_interp"] = solar["dst"].interpolate(method="linear")
    solar["dst_shift"] = solar["dst_interp"].shift(-60)
    solar["dst_shift"] = solar["dst_shift"].ffill()
    return solar


def aggregate_ten_minutes(
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    solar[NEW_COLS] = (
        solar[TRAIN_SHORT]
        .rolling(window=10, min_periods=1, center=False)
        .agg(["mean", "std"])
        .ffill()
        .bfill()
        .values
    )
    solar[MODEL_COLS] = solar[MODEL_COLS].astype(float)
    return solar


def process_training_data(
        solar: pd.DataFrame,
        tune_end: pd.Timedelta
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

    solar = remove_bad_data(solar)
    solar = fill_blanks(solar)
    norm_df = fit_norm(solar[solar["timedelta"] < tune_end + pd.Timedelta(hours=1)])
    solar[TRAIN_COLS] = (solar[TRAIN_COLS] - norm_df["median"]) / norm_df["iqr"]
    solar = interpolate_target(solar)
    solar = aggregate_ten_minutes(solar)

    assert solar[MODEL_COLS + ["dst_interp", "dst_shift"]].isnull().sum().sum() == 0

    solar = solar.iloc[10::10].reset_index(drop=True)
    return solar, norm_df


def process_forecast_data(
        solar: pd.DataFrame,
        norm_df: pd.DataFrame
    ) -> pd.DataFrame:

    solar.loc[solar["temperature"] < 1, ["temperature", "speed", "density"]] = np.nan
    solar["smoothed_ssn"] = solar["smoothed_ssn"].ffill()

    roll = solar[TRAIN_COLS].rolling(window=20, min_periods=5).mean().interpolate("linear", axis=0)
    solar[TRAIN_COLS] = solar[TRAIN_COLS].fillna(roll)
    solar[TRAIN_COLS] = solar[TRAIN_COLS].ffill(axis=0).bfill(axis=0)

    for c in TRAIN_COLS:
        solar[c] = solar[c].fillna(norm_df.loc[c, "median"])

    solar[TRAIN_COLS] = (solar[TRAIN_COLS] - norm_df["median"]) / norm_df["iqr"]
    solar = aggregate_ten_minutes(solar)

    assert solar[MODEL_COLS].isnull().sum().sum() == 0
    return solar
