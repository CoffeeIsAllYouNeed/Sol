import random
import time

import numpy as np
import optuna

from .metrics import scores
from .sol import SolAlgorithm, scaled_terms

RANGES = {
    "tau": (1.0, 50.0),
    "a": (0.1, 2.0),
    "b": (0.1, 2.0),
    "s_th": (0.1, 0.9),
}
SEED = 42
TRIALS = 200

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_sol(data, trials=TRIALS, seed=SEED):
    val = data.mask["val"]

    def objective(trial):
        p = {k: trial.suggest_float(k, *RANGES[k]) for k in RANGES}
        pred = SolAlgorithm(**p).predict(data.e_y, data.eps_c, data.period)
        return scores(data.y[val], pred[val])["F1"]

    random.seed(seed)
    np.random.seed(seed)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=trials)
    secs = time.perf_counter() - t0
    return study.best_params, study.best_value, secs


def find_threshold(s, y):
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], np.asarray(y)[order]
    tp = np.cumsum(y_sorted)
    k = np.arange(1, len(s) + 1)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    f1 = np.where(last, 2 * tp / (k + y_sorted.sum()), -1.0)
    i = int(np.argmax(f1))
    return float(s_sorted[i]), float(f1[i])


def tune_horizon(df, ey_max, eps_max, start, trials=TRIALS, seed=SEED):
    e_y, eps_c = scaled_terms(df, ey_max, eps_max)
    groups = df["period"].to_numpy()
    mask = (df["train"] & df["dst_target"].notna()).to_numpy()
    y = df["storm"].to_numpy()[mask]

    def objective(trial):
        sol = SolAlgorithm(
            tau=trial.suggest_float("tau", 1.0, 120.0, log=True),
            a=trial.suggest_float("a", 0.0, 5.0),
            b=trial.suggest_float("b", 0.0, 5.0),
            s_th=0.0,
        )
        s = sol.state(e_y, eps_c, groups)
        s_th, f1 = find_threshold(s[mask], y)
        trial.set_user_attr("s_th", s_th)
        return f1

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.enqueue_trial({k: start[k] for k in ("tau", "a", "b")})
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=trials)
    secs = time.perf_counter() - t0
    params = dict(study.best_params, s_th=study.best_trial.user_attrs["s_th"])
    return params, secs
