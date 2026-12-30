from pathlib import Path

import pandas as pd

from sol.hyperparameter_tuner import N_TRIALS

from .sol_runner import add_target, evaluate_periods, prepare_magnet, tune_periods

HORIZONS = range(1, 25)
SEED = 42


def run_horizons(
        public_folder: str | Path,
        private_folder: str | Path,
        horizons: range = HORIZONS,
        seed: int = SEED,
        n_trials: int = N_TRIALS
    ) -> pd.DataFrame:

    public_hours = prepare_magnet(public_folder)
    private_hours = prepare_magnet(private_folder)
    rows = []

    for horizon in horizons:
        public = add_target(public_hours, horizon)
        private = add_target(private_hours, horizon)
        results, _ = evaluate_periods(private, tune_periods(public, seed, horizon, n_trials))
        rows.append({"horizon": horizon, "recall": results["recall"].mean(), "f2": results["f2"].mean()})

    return pd.DataFrame(rows)
