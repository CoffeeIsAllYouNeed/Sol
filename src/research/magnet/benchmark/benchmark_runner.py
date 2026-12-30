from pathlib import Path

import numpy as np
import pandas as pd

from ...utils.constants import STORM_THRESHOLD, WARM_UP_HOURS
from ...utils.evaluator import evaluate_forecast
from ..sol_runner import SEEDS, add_target, prepare_magnet
from .utils.magnet_reader import read_magnet

MODELS = ["TriQXNet", "Ali", "Trotta", "Medina & Medina", "Eissa & Amer"]


def run_model(
        model: str,
        public: dict[str, pd.DataFrame],
        private: dict[str, pd.DataFrame],
        period: str,
        seed: int,
        output_folder: Path
    ) -> pd.DataFrame:

    weights = output_folder / f"{model.replace(' & ', '_').replace(' ', '_')}_{period}_{seed}.weights.h5"

    if model == "TriQXNet":
        from .baselines.triqxnet.runner import run_triqxnet
        return run_triqxnet(public, private, period, weights, seed)
    if model == "Ali":
        from .baselines.ali.runner import run_ali
        return run_ali(public, private, period, weights, seed)
    if model == "Trotta":
        from .baselines.trotta.runner import run_trotta
        return run_trotta(public, private, period, seed)
    if model == "Medina & Medina":
        from .baselines.medina.runner import run_medina
        return run_medina(public, private, period, seed)

    from .baselines.eissa.runner import run_eissa
    return run_eissa(public, private, period, seed)


def build_scored_hours(
        private_folder: str | Path
    ) -> pd.DataFrame:

    private = add_target(prepare_magnet(private_folder))
    keep = private.groupby("period").cumcount() >= WARM_UP_HOURS
    hours = private[keep]

    return pd.DataFrame({
        "period": hours["period"].to_numpy(),
        "timedelta": (hours["timedelta"] + pd.Timedelta(hours=1)).to_numpy(),
        "storm": (hours["target"] <= STORM_THRESHOLD).to_numpy(),
    })


def score_forecasts(
        forecasts: pd.DataFrame,
        scored_hours: pd.DataFrame
    ) -> list[dict]:

    merged = scored_hours.merge(forecasts, on=["period", "timedelta"], how="left")
    merged = merged.dropna(subset=["prediction"])
    rows = []

    for test, part in merged.groupby("period"):
        y_pred = part["prediction"].to_numpy(dtype=float) <= STORM_THRESHOLD
        rows.append({"test": test, **evaluate_forecast(part["storm"].to_numpy(), y_pred)})

    return rows


def run_benchmarks(
        public_folder: str | Path,
        private_folder: str | Path,
        output_folder: str | Path,
        models: list[str] = MODELS,
        seeds: list[int] = SEEDS
    ) -> pd.DataFrame:

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    public, private = read_magnet(public_folder), read_magnet(private_folder)
    scored_hours = build_scored_hours(private_folder)
    periods = public["dst_labels"].index.get_level_values("period").unique()
    results = []

    for seed in seeds:
        for model in models:
            for period in periods:
                forecasts = run_model(model, public, private, period, seed, output_folder)
                forecasts["timedelta"] = pd.to_timedelta(forecasts["timedelta"])
                for row in score_forecasts(forecasts, scored_hours):
                    results.append({"model": model, "seed": seed, "train": period, **row})
                pd.DataFrame(results).to_csv(output_folder / "benchmark_results.csv", index=False)

    return pd.DataFrame(results)
