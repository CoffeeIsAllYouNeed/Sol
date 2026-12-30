import numpy as np
import pandas as pd
import tensorflow as tf

from .dataset_builder import TIMESTEPS
from .feature_preprocessor import XCOLS

PREDICTION_LIMITS = (-2000, 500)
FALLBACK_PREDICTION = -11
FORECAST_BATCH_SIZE = 768


def forecast_dst(
        model: tf.keras.Model,
        features: pd.DataFrame
    ) -> pd.DataFrame:

    forecasts = []

    for period, period_df in features.groupby("period"):
        inputs = period_df[XCOLS].to_numpy()
        n_forecasts = len(inputs) - TIMESTEPS
        windows = tf.keras.utils.timeseries_dataset_from_array(
            inputs, None, TIMESTEPS, batch_size=FORECAST_BATCH_SIZE, shuffle=False)
        prediction = model.predict(windows, verbose=0)[:n_forecasts, 0]
        prediction = np.where(np.isfinite(prediction), prediction, FALLBACK_PREDICTION)
        prediction = np.clip(prediction, *PREDICTION_LIMITS)

        forecasts.append(pd.DataFrame({
            "period": period,
            "timedelta": period_df.index.get_level_values("timedelta")[TIMESTEPS:TIMESTEPS + n_forecasts],
            "prediction": prediction,
        }))

    return pd.concat(forecasts, ignore_index=True)
