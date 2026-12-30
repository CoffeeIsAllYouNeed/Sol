import numpy as np
import optuna
import pandas as pd
from scipy.signal import lfilter

from research.utils.constants import STORM_THRESHOLD, WARM_UP_HOURS, WEAK_STORM_LIMIT

I_RANGE = (-1.0, 1.0)
TAU_RANGE = (15.0, 20.0)
STEP = 0.01
THRESHOLDS = np.round(np.arange(0.0, 20.0 + 0.005, 0.01), 2)
N_TRIALS = 1000
HORIZON = 1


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


def tune_sol(
        tune_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        n_trials: int = N_TRIALS,
        seed: int = 42,
        horizon: int = HORIZON
    ) -> dict[str, float]:

    tune_term_1, tune_term_2 = calculate_terms(tune_data)
    s1_max = float(tune_term_1.max())
    s2_max = float(tune_term_2.max())

    term_1, term_2 = calculate_terms(validation_data)
    dst = validation_data["dst"].to_numpy(dtype=float)[WARM_UP_HOURS + horizon:]
    labels = dst <= STORM_THRESHOLD
    weak_hours = dst > WEAK_STORM_LIMIT
    end = len(term_1) - horizon

    def objective(trial: optuna.Trial) -> float:
        i1 = trial.suggest_float("i1", *I_RANGE, step=STEP)
        i2 = trial.suggest_float("i2", *I_RANGE, step=STEP)
        tau = trial.suggest_float("tau", *TAU_RANGE, step=STEP)

        disturbance = calculate_disturbance(term_1, term_2, i1, i2, s1_max, s2_max, tau)
        disturbance = disturbance[WARM_UP_HOURS:end]

        weak_scores = score_thresholds(disturbance[weak_hours], labels[weak_hours], THRESHOLDS)
        d_th = float(THRESHOLDS[np.argmax(weak_scores)])
        trial.set_user_attr("d_th", d_th)

        return float(score_thresholds(disturbance, labels, np.array([d_th]))[0])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial

    return {
        "i1": best.params["i1"],
        "i2": best.params["i2"],
        "tau": best.params["tau"],
        "d_th": best.user_attrs["d_th"],
        "s1_max": s1_max,
        "s2_max": s2_max,
        "score": best.value,
    }
