import pandas as pd

from ...utils.magnet_reader import select_period
from ...utils.period_cutter import cut_period
from .data_merger import merge_data
from .dst_forecaster import forecast_dst
from .feature_processor import process_forecast_data, process_training_data
from .model_trainer import train_models


def run_trotta(
        public: dict[str, pd.DataFrame],
        private: dict[str, pd.DataFrame],
        period: str,
        seed: int | None = None
    ) -> pd.DataFrame:

    public = select_period(public, period)
    tune_end, _ = cut_period(public["dst_labels"], period)

    solar = merge_data(public["solar_wind"], public["sunspots"], public["dst_labels"])
    solar, norm_df = process_training_data(solar, tune_end)
    models = train_models(solar, tune_end, seed)

    forecasts = []

    for name in private["dst_labels"].index.get_level_values("period").unique():
        private_period = select_period(private, name)
        private_solar = merge_data(private_period["solar_wind"], private_period["sunspots"],
                                   private_period["dst_labels"])
        forecasts.append(forecast_dst(models, process_forecast_data(private_solar, norm_df)))

    return pd.concat(forecasts, ignore_index=True)
