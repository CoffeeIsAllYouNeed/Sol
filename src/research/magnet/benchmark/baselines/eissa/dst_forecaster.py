import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from .conv_net import ConvNet
from .ensemble_trainer import TIME_STEPS

FALLBACK_PREDICTION = -12
CHUNK_SIZE = 1024


def forecast_dst(
        ensemble: list[ConvNet],
        scaler: StandardScaler,
        features: pd.DataFrame,
        xcols: list[str]
    ) -> pd.DataFrame:

    forecasts = []

    for period, period_df in features.groupby("period"):
        values = scaler.transform(period_df[xcols])
        rows = np.arange(TIME_STEPS, len(values))
        prediction = []

        with torch.no_grad():
            for start in range(0, len(rows), CHUNK_SIZE):
                chunk = rows[start:start + CHUNK_SIZE]
                windows = np.stack([values[row - TIME_STEPS:row].transpose(1, 0) for row in chunk])
                windows = torch.FloatTensor(windows)
                prediction.append(np.mean([model(windows)[:, 0].numpy() for model in ensemble], axis=0))

        prediction = np.concatenate(prediction)
        prediction = np.where(np.isfinite(prediction), prediction, FALLBACK_PREDICTION)

        forecasts.append(pd.DataFrame({
            "period": period,
            "timedelta": period_df.index.get_level_values("timedelta")[rows],
            "prediction": prediction,
        }))

    return pd.concat(forecasts, ignore_index=True)
