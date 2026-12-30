from pathlib import Path

import numpy as np
import pandas as pd

from geomagcast.core import calculate_terms, forecast_disturbance
from geomagcast.training import N_TRIALS, find_label_ends, retune_hourly
from geomagcast.training import tune as tune_sol

from ..utils.constants import STORM_THRESHOLD, WARM_UP_HOURS
from ..utils.data_loader import load_data
from ..utils.data_splitter import split_data
from ..utils.evaluator import evaluate_forecast
from .utils.data_averager import avg_1h
from .utils.data_merger import merge_data
from .utils.dst_range_evaluator import evaluate_dst_ranges
from .utils.missing_values_handler import drop_missing_value

FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]
SEEDS = [40, 41, 42]
HORIZON = 1


def prepare_magnet(
        folder: str | Path
    ) -> pd.DataFrame:

    folder = Path(folder)
    solar_wind = load_data(folder / "solar_wind.csv")[["period", "timedelta", *FEATURES]]
    dst = load_data(folder / "dst_labels.csv")
    dst["timedelta"] = pd.to_timedelta(dst["timedelta"])

    return merge_data(avg_1h(solar_wind), dst)


def add_target(
        data: pd.DataFrame,
        horizon: int = HORIZON
    ) -> pd.DataFrame:

    data = data.assign(target=data.groupby("period")["dst"].shift(-horizon))
    data = drop_missing_value(data)
    return data.dropna(subset=["target"]).reset_index(drop=True)


def tune_periods(
        public: pd.DataFrame,
        seed: int,
        horizon: int = HORIZON,
        n_trials: int = N_TRIALS
    ) -> dict[str, dict[str, float]]:

    params = {}

    for period, part in public.groupby("period"):
        tune_data, validation_data, _ = split_data(part)
        validation_data = validation_data.assign(dst=validation_data["target"].shift(horizon))
        params[period] = tune_sol(tune_data, validation_data, n_trials=n_trials, seed=seed, horizon=horizon)

    return params


def forecast_retuned(
        rows: pd.DataFrame,
        params: dict[str, float],
        horizon: int = HORIZON
    ) -> np.ndarray:

    term_1, term_2 = calculate_terms(rows)
    target = rows["target"].to_numpy(dtype=float)
    disturbance, d_th = retune_hourly(term_1 / params["s1_max"], term_2 / params["s2_max"],
                                      (target <= STORM_THRESHOLD).astype(float), target,
                                      find_label_ends(rows["timedelta"], horizon), params,
                                      np.arange(len(rows)))
    return disturbance >= d_th


def evaluate_periods(
        private: pd.DataFrame,
        params: dict[str, dict[str, float]],
        retune: bool = False,
        horizon: int = HORIZON
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

    results, ranges = [], []

    for train, period_params in params.items():
        for test, rows in private.groupby("period"):
            rows = rows.reset_index(drop=True)
            keep = np.arange(len(rows)) >= WARM_UP_HOURS
            target = rows["target"].to_numpy(dtype=float)[keep]
            if retune:
                y_pred = forecast_retuned(rows, period_params, horizon)[keep]
            else:
                y_pred = (forecast_disturbance(rows, period_params) >= period_params["d_th"])[keep]
            pair = {"train": train, "test": test}

            results.append({**pair, **evaluate_forecast(target <= STORM_THRESHOLD, y_pred)})
            ranges.append(evaluate_dst_ranges(target, y_pred).assign(**pair))

    return pd.DataFrame(results), pd.concat(ranges, ignore_index=True)


def run_sol(
        public_folder: str | Path,
        private_folder: str | Path,
        seeds: list[int] = SEEDS,
        horizon: int = HORIZON,
        n_trials: int = N_TRIALS
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    public = add_target(prepare_magnet(public_folder), horizon)
    private = add_target(prepare_magnet(private_folder), horizon)
    results, ranges, params = [], [], []

    for seed in seeds:
        seed_params = tune_periods(public, seed, horizon, n_trials)
        seed_results, seed_ranges = evaluate_periods(private, seed_params, retune=True, horizon=horizon)
        results.append(seed_results.assign(seed=seed, model="Sol"))
        ranges.append(seed_ranges.assign(seed=seed))
        params.append(pd.DataFrame(seed_params).T.assign(seed=seed))

    return pd.concat(results, ignore_index=True), pd.concat(ranges, ignore_index=True), pd.concat(params)
