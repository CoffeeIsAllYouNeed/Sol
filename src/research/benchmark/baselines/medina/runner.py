import pandas as pd

from ...utils.magnet_reader import select_period
from ...utils.period_cutter import cut_period
from .dst_forecaster import forecast_dst
from .experiment_runner import run_experiment
from .experiments import EXPERIMENTS
from .feature_engineer import N_JOBS, build_features


def run_medina(
        public: dict[str, pd.DataFrame],
        private: dict[str, pd.DataFrame],
        period: str,
        seed: int | None = None,
        n_jobs: int = N_JOBS
    ) -> pd.DataFrame:

    public = select_period(public, period)
    tune_end, validation_end = cut_period(public["dst_labels"], period)

    data = build_features(public, n_jobs)
    train_data = data[data["timedelta"] <= tune_end].reset_index(drop=True)
    valid_data = data[(data["timedelta"] > tune_end) & (data["timedelta"] <= validation_end)].reset_index(drop=True)

    repos = {name: run_experiment(name, train_data, valid_data, seed) for name in EXPERIMENTS}
    private_data = build_features(private, n_jobs)

    return forecast_dst(repos, private_data)
