import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ._typing import SolParams
from .compat import import_optuna, import_torch
from .core import (
    STORM_THRESHOLD,
    THRESHOLDS,
    WARM_UP_HOURS,
    WEAK_STORM_LIMIT,
    calculate_disturbance,
    calculate_terms,
    score_thresholds,
)

I_RANGE = (-1.0, 1.0)
TAU_RANGE = (15.0, 20.0)
STEP = 0.01
N_TRIALS = 1000
HORIZON = 1
WINDOW = 720
TAUS = np.round(np.arange(15.0, 20.0 + 0.001, 0.5), 2)
I_GRID = np.round(np.arange(-1.0, 1.0 + 0.001, 0.1), 2)


def tune(
        tune_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        n_trials: int = N_TRIALS,
        seed: int = 42,
        horizon: int = HORIZON
    ) -> SolParams:

    tune_term_1, tune_term_2 = calculate_terms(tune_data)
    s1_max = float(tune_term_1.max())
    s2_max = float(tune_term_2.max())

    term_1, term_2 = calculate_terms(validation_data)
    dst = validation_data["dst"].to_numpy(dtype=float)[WARM_UP_HOURS + horizon:]
    labels = dst <= STORM_THRESHOLD
    weak_hours = dst > WEAK_STORM_LIMIT
    end = len(term_1) - horizon

    def objective(trial) -> float:
        i1 = trial.suggest_float("i1", *I_RANGE, step=STEP)
        i2 = trial.suggest_float("i2", *I_RANGE, step=STEP)
        tau = trial.suggest_float("tau", *TAU_RANGE, step=STEP)

        disturbance = calculate_disturbance(term_1, term_2, i1, i2, s1_max, s2_max, tau)
        disturbance = disturbance[WARM_UP_HOURS:end]

        weak_scores = score_thresholds(disturbance[weak_hours], labels[weak_hours], THRESHOLDS)
        d_th = float(THRESHOLDS[np.argmax(weak_scores)])
        trial.set_user_attr("d_th", d_th)

        return float(score_thresholds(disturbance, labels, np.array([d_th]))[0])

    optuna = import_optuna()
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


def decay_filter(
        values: np.ndarray,
        tau: float
    ) -> np.ndarray:

    return lfilter([1.0], [1.0, -np.exp(-1.0 / tau)], values)


def find_label_ends(
        time: pd.Series,
        horizon: int = HORIZON
    ) -> np.ndarray:

    times = time.to_numpy()
    known = (time - pd.Timedelta(hours=horizon)).to_numpy()

    return np.searchsorted(times, known, side="right")


def retune_hourly(
        term_1: np.ndarray,
        term_2: np.ndarray,
        storm: np.ndarray,
        target: np.ndarray,
        label_ends: np.ndarray,
        initial: SolParams,
        rows: np.ndarray,
        window: int = WINDOW
    ) -> tuple[np.ndarray, np.ndarray]:

    torch = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i1_grid, i2_grid = np.meshgrid(I_GRID, I_GRID, indexing="ij")
    i1_grid, i2_grid = i1_grid.ravel(), i2_grid.ravel()
    n_pairs, n_bins = len(i1_grid), len(THRESHOLDS) + 1
    n_settings = len(TAUS) * n_pairs

    filtered_1 = np.stack([decay_filter(term_1, tau) for tau in TAUS])
    filtered_2 = np.stack([decay_filter(term_2, tau) for tau in TAUS])
    filtered_1_t = torch.tensor(filtered_1, device=device, dtype=torch.float32)
    filtered_2_t = torch.tensor(filtered_2, device=device, dtype=torch.float32)
    i1_t = torch.tensor(i1_grid, device=device, dtype=torch.float32)[None, :, None]
    i2_t = torch.tensor(i2_grid, device=device, dtype=torch.float32)[None, :, None]
    thresholds_t = torch.tensor(THRESHOLDS, device=device, dtype=torch.float32)
    offsets = (torch.arange(n_settings, device=device) * n_bins)[:, None]
    storm_t = torch.tensor(np.nan_to_num(storm), device=device, dtype=torch.float32)

    initial_disturbance = (decay_filter(initial["i1"] * term_1, initial["tau"])
                           + decay_filter(initial["i2"] * term_2, initial["tau"]))
    disturbance = np.full(len(term_1), np.nan)
    d_th = np.full(len(term_1), np.nan)
    current = None

    for row in rows:
        end = int(label_ends[row])
        start = max(0, end - window)
        hours = np.arange(start, end)
        valid = ~np.isnan(storm[hours]) & ~np.isnan(target[hours])
        hours = hours[valid]
        weak = target[hours] > WEAK_STORM_LIMIT

        if len(hours) < window or storm[hours][weak].sum() == 0:
            if current is None:
                disturbance[row] = initial_disturbance[row]
                d_th[row] = initial["d_th"]
            else:
                tau_index, i1, i2, threshold = current
                disturbance[row] = i1 * filtered_1[tau_index, row] + i2 * filtered_2[tau_index, row]
                d_th[row] = threshold
            continue

        index = torch.tensor(hours, device=device)
        grid = (i1_t * filtered_1_t[:, None, index] + i2_t * filtered_2_t[:, None, index]).reshape(n_settings, -1)
        bins = torch.bucketize(grid, thresholds_t, right=True) + offsets
        labels = storm_t[index].repeat(n_settings)

        alerts = torch.zeros(n_settings * n_bins, device=device).scatter_add_(
            0, bins.reshape(-1), torch.ones_like(labels)).reshape(n_settings, n_bins)
        hits = torch.zeros(n_settings * n_bins, device=device).scatter_add_(
            0, bins.reshape(-1), labels).reshape(n_settings, n_bins)
        alerts = alerts.flip(1).cumsum(1).flip(1)[:, 1:]
        hits = hits.flip(1).cumsum(1).flip(1)[:, 1:]

        storms = max(float(storm[hours].sum()), 1.0)
        scores = (hits / storms + 2 * hits / (alerts + storms)) / 2
        best = int(scores.max(1).values.argmax())
        tau_index, pair_index = best // n_pairs, best % n_pairs
        i1, i2 = float(i1_grid[pair_index]), float(i2_grid[pair_index])

        window_disturbance = i1 * filtered_1[tau_index, hours] + i2 * filtered_2[tau_index, hours]
        weak_scores = score_thresholds(window_disturbance[weak], storm[hours][weak].astype(bool), THRESHOLDS)

        current = (tau_index, i1, i2, float(THRESHOLDS[np.argmax(weak_scores)]))
        disturbance[row] = i1 * filtered_1[tau_index, row] + i2 * filtered_2[tau_index, row]
        d_th[row] = current[3]

    return disturbance, d_th
