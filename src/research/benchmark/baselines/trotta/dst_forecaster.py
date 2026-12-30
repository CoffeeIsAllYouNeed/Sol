import numpy as np
import pandas as pd
import tensorflow as tf

from .feature_processor import MODEL_COLS

PREDICTION_LIMITS = (-2000, 500)
MINUTES = 24 * 60 * 7
CHUNK_SIZE = 2048


def forecast_dst(
        models: list[tf.keras.Model],
        solar: pd.DataFrame
    ) -> pd.DataFrame:

    forecasts = []

    for period, period_df in solar.groupby("period"):
        values = period_df[MODEL_COLS].to_numpy()
        time = period_df["timedelta"].reset_index(drop=True)
        hour_rows = np.flatnonzero((time.dt.seconds % 3600 == 0).to_numpy())
        hour_rows = hour_rows[hour_rows >= MINUTES]
        prediction = []

        for start in range(0, len(hour_rows), CHUNK_SIZE):
            rows = hour_rows[start:start + CHUNK_SIZE]
            windows = np.stack([values[row - MINUTES + 9:row:10] for row in rows])
            prediction.append(np.mean([np.array(model.predict(windows, verbose=0)).flatten()
                                       for model in models], axis=0))

        prediction = np.clip(np.concatenate(prediction), *PREDICTION_LIMITS)

        forecasts.append(pd.DataFrame({
            "period": period,
            "timedelta": time.iloc[hour_rows].to_numpy(),
            "prediction": prediction,
        }))

    return pd.concat(forecasts, ignore_index=True)
