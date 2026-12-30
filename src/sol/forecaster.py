import numpy as np
import pandas as pd

from .hyperparameter_tuner import calculate_disturbance, calculate_terms


def forecast_disturbance(
        data: pd.DataFrame,
        params: dict[str, float]
    ) -> np.ndarray:

    term_1, term_2 = calculate_terms(data)
    return calculate_disturbance(term_1, term_2, params["i1"], params["i2"],
                                 params["s1_max"], params["s2_max"], params["tau"])


def forecast_storms(
        data: pd.DataFrame,
        params: dict[str, float]
    ) -> np.ndarray:

    return forecast_disturbance(data, params) >= params["d_th"]
