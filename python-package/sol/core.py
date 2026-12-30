import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ._typing import SolParams

STORM_THRESHOLD = -30
WEAK_STORM_LIMIT = -50
WARM_UP_HOURS = 24
THRESHOLDS = np.round(np.arange(0.0, 20.0 + 0.005, 0.01), 2)


def calculate_terms(
        data: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:

    v = data["speed"].to_numpy(dtype=float)
    b_s = np.maximum(0.0, -data["bz_gsm"].to_numpy(dtype=float))
    b = data["bt"].to_numpy(dtype=float)
    theta = np.radians(data["theta_gsm"].to_numpy(dtype=float))

    return v ** 2 * b_s, v ** 4 * b ** 2 * np.sin(theta) ** 2


def calculate_disturbance(
        term_1: np.ndarray,
        term_2: np.ndarray,
        i1: float,
        i2: float,
        s1_max: float,
        s2_max: float,
        tau: float
    ) -> np.ndarray:

    drive = i1 * term_1 / s1_max + i2 * term_2 / s2_max
    return lfilter([1.0], [1.0, -np.exp(-1.0 / tau)], drive)


def score_thresholds(
        disturbance: np.ndarray,
        labels: np.ndarray,
        thresholds: np.ndarray
    ) -> np.ndarray:

    forecasts = disturbance[None, :] >= thresholds[:, None]
    tp = (forecasts & labels).sum(axis=1)
    fp = (forecasts & ~labels).sum(axis=1)
    fn = labels.sum() - tp

    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(2 * tp + fn + fp > 0, 2 * tp / np.maximum(2 * tp + fn + fp, 1), 0.0)

    return (recall + f1) / 2


def forecast_disturbance(
        data: pd.DataFrame,
        params: SolParams
    ) -> np.ndarray:

    term_1, term_2 = calculate_terms(data)
    return calculate_disturbance(term_1, term_2, params["i1"], params["i2"],
                                 params["s1_max"], params["s2_max"], params["tau"])


def forecast_storms(
        data: pd.DataFrame,
        params: SolParams
    ) -> np.ndarray:

    return forecast_disturbance(data, params) >= params["d_th"]
