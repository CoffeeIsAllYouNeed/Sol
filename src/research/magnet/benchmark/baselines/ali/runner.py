from pathlib import Path

import pandas as pd

from ...utils.magnet_reader import select_period
from ...utils.period_cutter import cut_period, slice_minutes, split_rows
from .dst_forecaster import forecast_dst
from .feature_preprocessor import SOLAR_WIND_FEATURES, preprocess_features
from .label_processor import process_labels
from .model_trainer import train_model


def run_ali(
        public: dict[str, pd.DataFrame],
        private: dict[str, pd.DataFrame],
        period: str,
        checkpoint_path: str | Path,
        seed: int | None = None
    ) -> pd.DataFrame:

    public = select_period(public, period)
    tune_end, validation_end = cut_period(public["dst_labels"], period)

    _, scaler, imputer = preprocess_features(
        slice_minutes(public["solar_wind"], tune_end), slice_minutes(public["sunspots"], tune_end),
        subset=SOLAR_WIND_FEATURES)
    features, _, _ = preprocess_features(
        public["solar_wind"], public["sunspots"], scaler=scaler, imputer=imputer,
        subset=SOLAR_WIND_FEATURES)
    data = process_labels(public["dst_labels"]).join(features)
    train, val = split_rows(data, tune_end, validation_end)
    model = train_model(train, val, checkpoint_path, seed)

    private_features, _, _ = preprocess_features(
        private["solar_wind"], private["sunspots"], scaler=scaler, imputer=imputer,
        subset=SOLAR_WIND_FEATURES)
    private_data = process_labels(private["dst_labels"]).join(private_features)

    return forecast_dst(model, private_data)
