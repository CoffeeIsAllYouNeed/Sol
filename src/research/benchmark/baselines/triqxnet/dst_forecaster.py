import pandas as pd
import tensorflow as tf

from .dataset_builder import BATCH_SIZE, TIMESTEPS
from .feature_preprocessor import XCOLS


def forecast_dst(
        model: tf.keras.Model,
        features: pd.DataFrame
    ) -> pd.DataFrame:

    forecasts = []

    for period, period_df in features.groupby("period"):
        inputs = period_df[XCOLS].to_numpy()
        n_forecasts = len(inputs) - TIMESTEPS
        windows = tf.keras.utils.timeseries_dataset_from_array(
            inputs, None, TIMESTEPS, batch_size=BATCH_SIZE, shuffle=False)
        prediction = model.predict(windows, verbose=0)[:n_forecasts, 0]

        forecasts.append(pd.DataFrame({
            "period": period,
            "timedelta": period_df.index.get_level_values("timedelta")[TIMESTEPS:TIMESTEPS + n_forecasts],
            "prediction": prediction,
        }))

    return pd.concat(forecasts, ignore_index=True)
