from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]
THRESHOLD = -30


def load_data(path, columns=None):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path, usecols=columns)


def load_magnet(folder, columns=FEATURES):
    labels = load_data(Path(folder) / "dst_labels.csv")
    wind = load_data(Path(folder) / "solar_wind.csv",
                     ["period", "timedelta", *columns])
    labels["timedelta"] = pd.to_timedelta(labels["timedelta"])
    wind["timedelta"] = pd.to_timedelta(wind["timedelta"]).dt.floor("h")
    return labels.merge(
        wind.groupby(["period", "timedelta"], as_index=False)[columns].mean(),
        on=["period", "timedelta"], how="left",
    ).sort_values(["period", "timedelta"], ignore_index=True)


def add_target(hourly, horizon=1, threshold=THRESHOLD):
    df = hourly.assign(target=hourly.groupby("period")["dst"].shift(-horizon))
    df = df.dropna(subset=[*FEATURES, "target"]).reset_index(drop=True)
    return df.assign(storm=(df["target"] <= threshold).astype(int))


def load_starlink(path, threshold=THRESHOLD, horizon=24):
    case = load_data(path).rename(columns={
        "V_kms": "speed", "B_z_gsm_nT": "bz_gsm", "B_t_nT": "bt",
        "Dst_nT": "dst", "B_x_gsm_nT": "bx", "B_y_gsm_nT": "by",
    })
    for col, limit in {"speed": 9999, "bt": 999, "bx": 999, "by": 999,
                       "bz_gsm": 999, "dst": 99999}.items():
        case[col] = case[col].mask(case[col].abs() >= limit)
    case["theta_gsm"] = np.degrees(
        np.arctan2(case["bz_gsm"], np.hypot(case["bx"], case["by"]))
    )
    case["time"] = pd.to_datetime(case["time_utc"])
    wind = case.dropna(subset=FEATURES).reset_index(drop=True)
    truth = case.set_index("time")["dst"].reindex(
        wind["time"] + pd.Timedelta(hours=horizon)
    )
    storm = (truth <= threshold).where(truth.notna()).astype(float).to_numpy()
    return case, wind, storm
