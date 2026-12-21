import pickle
import time

import numpy as np
import optuna
import pandas as pd

from .sol_code.sol import Sol

SOL = "Sol Algorithm"
SPLIT = (0.70, 0.20, 0.10)
RANGES = {"i1": (-1.0, 1.0), "i2": (-1.0, 1.0), "tau": (15.0, 20.0)}
D_TH = np.round(np.arange(0.0, 20.005, 0.01), 2)
WEAK = -50.0


def split_data(df, group=None, ratios=SPLIT):
    rows = df.groupby(group) if group else df.groupby(np.zeros(len(df)))
    position, size = rows.cumcount(), rows["storm"].transform("size")
    return df.assign(split=np.select(
        [position < (size * ratios[0]).astype(int),
         position < (size * (ratios[0] + ratios[1])).astype(int)],
        ["train", "val"], "test",
    ))


def evaluate_predictions(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp, fn = int((y_pred > y_true).sum()), int((y_pred < y_true).sum())
    return {
        "Recall": tp / (tp + fn) if tp + fn else 0.0,
        "F1-Score": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "F2-Score": 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0,
    }


def tune_threshold(d, storm, dst, weak=WEAK):
    keep = np.asarray(dst, float) > weak
    d, y = np.asarray(d, float)[keep], np.asarray(storm, float)[keep]
    j, k = np.searchsorted(D_TH, d, side="right"), len(D_TH) + 1
    alerts = np.bincount(j, minlength=k)[::-1].cumsum()[::-1][1:]
    hits = np.bincount(j, y, k)[::-1].cumsum()[::-1][1:]
    total = max(y.sum(), 1)
    score = (hits / total + 2 * hits / (alerts + total)) / 2
    return float(D_TH[score.argmax()])


def tune_models(df, X=None, models=(SOL,), trials=1000, seed=42):
    split, y = df["split"].to_numpy(), df["storm"].to_numpy()
    sol = Sol(0.0, 0.0, 1.0, 0.0).fit(df[split == "train"])
    rows, storms = df[split != "test"], y[split == "val"].astype(float)
    val = split[split != "test"] == "val"

    def score_trial(trial):
        for k, (lo, hi) in RANGES.items():
            setattr(sol, k, trial.suggest_float(k, lo, hi, step=0.01))
        d = sol.predict(rows)[1][val]
        j, k = np.searchsorted(D_TH, d, side="right"), len(D_TH) + 1
        alerts = np.bincount(j, minlength=k)[::-1].cumsum()[::-1][1:]
        hits = np.bincount(j, storms, k)[::-1].cumsum()[::-1][1:]
        total = max(storms.sum(), 1)
        score = (hits / total + 2 * hits / (alerts + total)) / 2
        trial.set_user_attr("d_th", float(D_TH[score.argmax()]))
        return float(score.max())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(score_trial, n_trials=trials)
    for k, v in study.best_params.items():
        setattr(sol, k, v)
    d_th = tune_threshold(sol.predict(rows)[1][val], storms,
                          rows["target"].to_numpy()[val])
    return {SOL: {**study.best_params, "d_th": d_th}}


def train_models(df, params):
    train, test = df["split"] == "train", (df["split"] == "test").to_numpy()
    model = Sol(**params[SOL]).fit(df[train])
    t0 = time.perf_counter()
    pred = model.predict(df)[0][test]
    return [{
        "Model": SOL,
        "Prediction": pred,
        "Run time (s)": time.perf_counter() - t0,
        "Size (bytes)": len(pickle.dumps(model)),
    }]


def test_models(df, test, all_params, group="period", warmup=24):
    tests = {
        name: part.reset_index(drop=True)
        for name, part in test.groupby(group)
    }
    runs = []
    for source, part in df.groupby(group):
        part = part.reset_index(drop=True)
        train = (part["split"] == "train").to_numpy()
        model = Sol(**all_params[source][SOL]).fit(part[train])
        size = len(pickle.dumps(model))
        for target, rows in tests.items():
            t0 = time.perf_counter()
            pred = model.predict(rows)[0]
            seconds = time.perf_counter() - t0
            keep = np.arange(len(rows)) >= warmup
            runs.append({
                "Train": source,
                "Test": target,
                "Model": SOL,
                "Run time (s)": seconds,
                "Size (bytes)": size,
                **evaluate_predictions(
                    rows["storm"].to_numpy()[keep], np.asarray(pred)[keep]
                ),
            })
    return pd.DataFrame(runs)


class ModelTrain:
    def __init__(self, group=None, trials=1000):
        self.group, self.trials = group, trials

    def run(self, df):
        df = split_data(df, self.group)
        results, all_params = [], {}
        for group, part in df.groupby(self.group) if self.group else [
            (None, df)
        ]:
            part = part.reset_index(drop=True)
            params = all_params[group] = tune_models(
                part, trials=self.trials
            )
            y_test = part.loc[part["split"] == "test", "storm"]
            for run in train_models(part, params):
                scores = evaluate_predictions(y_test, run.pop("Prediction"))
                results.append({"Group": group, **run, **scores})
        return pd.DataFrame(results), all_params
