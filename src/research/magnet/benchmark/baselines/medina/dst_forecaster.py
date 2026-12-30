import numpy as np
import pandas as pd

from .experiment_runner import predict_experiment

FALLBACK_PREDICTION = -12


def forecast_dst(
        repos: dict[str, dict],
        data: pd.DataFrame
    ) -> pd.DataFrame:

    prediction = np.mean([predict_experiment(repo, data) for repo in repos.values()], axis=0)
    prediction = np.where(np.isfinite(prediction), prediction, FALLBACK_PREDICTION)

    return pd.DataFrame({
        "period": data["period"].to_numpy(),
        "timedelta": data["timedelta"].to_numpy(),
        "prediction": prediction,
    })
