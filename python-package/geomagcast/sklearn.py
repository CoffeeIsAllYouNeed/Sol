import numpy as np
import pandas as pd

from ._typing import ArrayLike, SolParams
from .compat import BaseEstimator, ClassifierMixin
from .core import STORM_THRESHOLD, calculate_terms, forecast_disturbance
from .data import check_features
from .training import HORIZON, N_TRIALS, WINDOW, retune_hourly, tune

VALIDATION_FRACTION = 0.2
SEED = 42


class Sol(ClassifierMixin, BaseEstimator):
    def __init__(
            self,
            horizon: int = HORIZON,
            n_trials: int = N_TRIALS,
            seed: int = SEED,
            validation_fraction: float = VALIDATION_FRACTION,
            window: int = WINDOW
        ) -> None:

        self.horizon = horizon
        self.n_trials = n_trials
        self.seed = seed
        self.validation_fraction = validation_fraction
        self.window = window

    def fit(
            self,
            X: pd.DataFrame,
            y: ArrayLike
        ) -> "Sol":

        data = check_features(X).assign(dst=np.asarray(y, dtype=float))
        end = int(len(data) * (1 - self.validation_fraction))
        self.params_: SolParams = tune(data.iloc[:end], data.iloc[end:].reset_index(drop=True),
                                       self.n_trials, self.seed, self.horizon)
        self.classes_ = np.array([0, 1])
        return self

    def predict_disturbance(
            self,
            X: pd.DataFrame
        ) -> np.ndarray:

        return forecast_disturbance(check_features(X), self.params_)

    def predict(
            self,
            X: pd.DataFrame,
            y: ArrayLike | None = None
        ) -> np.ndarray:

        if y is None:
            return (self.predict_disturbance(X) >= self.params_["d_th"]).astype(int)

        data = check_features(X)
        target = pd.Series(np.asarray(y, dtype=float)).shift(-self.horizon).to_numpy()
        storm = np.where(np.isnan(target), np.nan, (target <= STORM_THRESHOLD).astype(float))
        term_1, term_2 = calculate_terms(data)
        label_ends = np.maximum(np.arange(len(data)) - self.horizon + 1, 0)
        disturbance, d_th = retune_hourly(term_1 / self.params_["s1_max"], term_2 / self.params_["s2_max"],
                                          storm, target, label_ends, self.params_, np.arange(len(data)),
                                          self.window)

        return (disturbance >= d_th).astype(int)
