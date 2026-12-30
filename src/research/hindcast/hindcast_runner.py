import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geomagcast.core import STORM_THRESHOLD, forecast_disturbance
from geomagcast.training import tune

from ..starlink.case_study_runner import FEATURES, load_omni
from ..starlink.utils.target_builder import HORIZON, build_target
from ..utils.data_splitter import split_data

SEED = 42


def run_hindcast(
        omni_path: str | Path,
        day: str,
        horizon: int = HORIZON,
        seed: int = SEED
    ) -> dict:

    start = pd.Timestamp(day)
    observed = load_omni(omni_path)
    data = build_target(observed.dropna(subset=FEATURES).reset_index(drop=True), observed, horizon)

    history = data[(data["time"] + pd.Timedelta(hours=horizon) < start).to_numpy()].dropna(subset=["target"])
    history = history.assign(dst=history["target"].shift(horizon)).dropna(subset=["dst"])
    tune_data, validation_data, _ = split_data(history)
    params = tune(tune_data, validation_data, seed=seed, horizon=horizon)

    target_time = data["time"] + pd.Timedelta(hours=horizon)
    in_day = ((target_time >= start) & (target_time < start + pd.Timedelta(days=1))).to_numpy()

    began = time.perf_counter()
    disturbance = forecast_disturbance(data, params)
    run_time = (time.perf_counter() - began) * 1000

    storm_forecast = bool((disturbance[in_day] >= params["d_th"]).any())
    storm_observed = bool((data["target"].to_numpy(dtype=float)[in_day] <= STORM_THRESHOLD).any())

    return {
        "date": start.strftime("%d %b %Y"),
        **{key: params[key] for key in ("i1", "i2", "tau", "s1_max", "s2_max", "d_th")},
        "d_t": float(np.max(disturbance[in_day])),
        "time_ms": run_time,
        "size_bytes": len(pickle.dumps(params)),
        "storm": "Yes" if storm_forecast else "No",
        "correct": storm_forecast == storm_observed,
    }


def format_row(
        row: dict
    ) -> str:

    values = [row["date"], f"{row['i1']:.2f}", f"{row['i2']:.2f}", f"{row['tau']:.2f}", f"{row['s1_max']:.2e}",
              f"{row['s2_max']:.2e}", f"{row['d_th']:.2f}", f"{row['d_t']:.2f}", f"{row['time_ms']:.2f}",
              str(row["size_bytes"]), row["storm"], "\u2705" if row["correct"] else "\u274c"]
    return "| " + " | ".join(values) + " |"


if __name__ == "__main__":
    print(format_row(run_hindcast(sys.argv[1], sys.argv[2])))
