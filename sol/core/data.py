from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .sol import STORM_DST, driving_terms

FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]
SPLIT = (0.70, 0.20, 0.10)
X_COLS = ["speed", "bz_gsm", "bt", "theta_rad", "e_y", "eps_c"]


def read_magnet(folder):
    folder = Path(folder)
    labels = pd.read_csv(folder / "labels.csv")
    wind = pd.read_csv(
        folder / "solar_wind.csv",
        usecols=["period", "timedelta", *FEATURES],
    )
    labels["timedelta"] = pd.to_timedelta(labels["timedelta"])
    wind["timedelta"] = pd.to_timedelta(wind["timedelta"]).dt.floor("h")
    return labels, wind


def hourly(labels, wind):
    mean = wind.groupby(["period", "timedelta"], as_index=False)[FEATURES]
    df = (
        labels.merge(mean.mean(), on=["period", "timedelta"], how="left")
        .sort_values(["period", "timedelta"])
        .reset_index(drop=True)
    )
    df[FEATURES] = df.groupby("period")[FEATURES].ffill()
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    df["hours"] = df["timedelta"].dt.total_seconds() / 3600.0
    return df


def add_labels(df, horizon=1, group="period"):
    if group in df:
        df["dst_target"] = df.groupby(group)["dst"].shift(-horizon)
    else:
        df["dst_target"] = df["dst"].shift(-horizon)
    df["storm"] = (df["dst_target"] <= STORM_DST).astype(int)
    return df


def add_split(df):
    df["split"] = "train"
    for _, idx in df.groupby("period").groups.items():
        idx = np.sort(np.asarray(idx))
        a = int(len(idx) * SPLIT[0])
        b = int(len(idx) * (SPLIT[0] + SPLIT[1]))
        df.loc[idx[a:b], "split"] = "val"
        df.loc[idx[b:], "split"] = "test"
    df["train"] = (df["split"] == "train").to_numpy()
    return df


def scaling_constants(df):
    e, c = driving_terms(df["speed"], df["bz_gsm"], df["bt"], df["theta_gsm"])
    train = df["train"].to_numpy()
    return float(e[train].max()), float(c[train].max())


def prepare(folder):
    labels, wind = read_magnet(folder)
    base = hourly(labels, wind)
    df = add_labels(base.copy(), horizon=1)
    df = df.dropna(subset=["dst_target"]).reset_index(drop=True)
    df = add_split(df)
    ey_max, eps_max = scaling_constants(df)
    e, c = driving_terms(df["speed"], df["bz_gsm"], df["bt"], df["theta_gsm"])
    df["e_y"], df["eps_c"] = e / ey_max, c / eps_max
    df["theta_rad"] = np.radians(df["theta_gsm"])
    mask = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    scaler = StandardScaler().fit(df.loc[mask["train"], X_COLS])
    return SimpleNamespace(
        base=base,
        frame=df,
        X=scaler.transform(df[X_COLS]),
        y=df["storm"].to_numpy(),
        period=df["period"].to_numpy(),
        e_y=df["e_y"].to_numpy(),
        eps_c=df["eps_c"].to_numpy(),
        mask=mask,
        ey_max=ey_max,
        eps_max=eps_max,
    )


def split_table(df):
    tbl = (
        df.groupby(["period", "split"])["storm"]
        .agg(Hours="size", Storm_hours="sum")
        .unstack("split")
        .reindex(columns=["train", "val", "test"], level=1)
    )
    tbl.loc["Total"] = tbl.sum()
    tbl.columns = [f"{s.capitalize()} {m.replace('_', ' ')}" for m, s in tbl]
    return tbl.astype(int)


def correlation(folder):
    folder = Path(folder)
    frames = []
    for name in ("labels", "satellite_pos", "solar_wind", "sunspots"):
        path = folder / f"{name}.csv"
        if path.exists():
            f = pd.read_csv(path)
            f["timedelta"] = pd.to_timedelta(f["timedelta"])
            frames.append(f)
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on=["period", "timedelta"], how="outer")
    df = df.sort_values(["period", "timedelta"]).reset_index(drop=True)
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df.groupby("period")[num].ffill()
    df[num] = df.groupby("period")[num].bfill()
    return df[num].corr()


def load_starlink(path):
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    fill = [
        ("V_kms", 9999),
        ("B_t_nT", 999),
        ("B_x_gsm_nT", 999),
        ("B_y_gsm_nT", 999),
        ("B_z_gsm_nT", 999),
        ("Dst_nT", 99999),
    ]
    for col, bad in fill:
        df.loc[df[col].abs() >= bad, col] = np.nan
    df = df.ffill()
    df["theta_gsm"] = np.degrees(
        np.arctan2(
            df["B_z_gsm_nT"], np.hypot(df["B_x_gsm_nT"], df["B_y_gsm_nT"])
        )
    )
    names = {
        "V_kms": "speed",
        "B_z_gsm_nT": "bz_gsm",
        "B_t_nT": "bt",
        "Dst_nT": "dst",
    }
    return df.rename(columns=names)
