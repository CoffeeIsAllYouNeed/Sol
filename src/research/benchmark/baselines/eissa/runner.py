import pandas as pd

from ...utils.magnet_reader import select_period
from ...utils.period_cutter import cut_period, split_rows
from .dst_forecaster import forecast_dst
from .ensemble_trainer import train_ensemble
from .feature_builder import Dataset


def run_eissa(
        public: dict[str, pd.DataFrame],
        private: dict[str, pd.DataFrame],
        period: str,
        seed: int | None = None
    ) -> pd.DataFrame:

    public = select_period(public, period)
    tune_end, validation_end = cut_period(public["dst_labels"], period)

    ds = Dataset(public["dst_labels"], public["sunspots"], public["solar_wind"],
                 satellites=public["satellite_positions"])
    ds.prepare()
    train, val = split_rows(ds.data, tune_end, validation_end)
    ensemble, scaler = train_ensemble(train, val, ds.XCOLS, seed)

    private_ds = Dataset(private["dst_labels"], private["sunspots"], private["solar_wind"],
                         satellites=private["satellite_positions"])
    private_ds.prepare()

    return forecast_dst(ensemble, scaler, private_ds.data, ds.XCOLS)
