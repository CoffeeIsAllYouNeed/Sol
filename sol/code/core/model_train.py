import pickle
import time

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis as LDA,
    QuadraticDiscriminantAnalysis as QDA,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from xgboost import XGBClassifier

from .sol_code.sol import Sol

SOL = "Sol Algorithm"
SEEDS = [7, 42, 91, 256, 813, 1024, 2025, 3407, 5821, 9137]
SPLIT = (0.70, 0.20, 0.10)
RANGES = {"i1": (-1.0, 1.0), "i2": (-1.0, 1.0), "tau": (15.0, 20.0)}
D_TH = np.round(np.arange(0.0, 20.005, 0.01), 2)
SVM, SVM_ROWS = ("Support Vector Machine", "Nu-SVM"), 20000
CW, TREE = [None, "balanced"], DecisionTreeClassifier

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(
        C=0.01, l1_ratio=1.0, solver="saga", max_iter=5000
    ),
    "Linear Discriminant Analysis": LDA(shrinkage=0.5, solver="lsqr"),
    "Quadratic Discriminant Analysis": QDA(reg_param=0.0),
    "Bernoulli Naive Bayes": BernoulliNB(alpha=0.01, binarize=1.0),
    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=7, p=1, weights="distance", n_jobs=-1
    ),
    "Radius Neighbors": RadiusNeighborsClassifier(
        radius=0.5, weights="distance", outlier_label="most_frequent"
    ),
    "Support Vector Machine": SVC(C=100, gamma=0.1),
    "Nu-SVM": NuSVC(gamma=1, nu=0.05),
    "Decision Tree": TREE(criterion="entropy", min_samples_leaf=50),
    "Extra Tree": ExtraTreeClassifier(max_depth=12, min_samples_leaf=5),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=30, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1,
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300, max_features=0.5, min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1,
    ),
    "Bagging": BaggingClassifier(
        n_estimators=200, max_samples=0.5, bootstrap=False, n_jobs=-1
    ),
    "AdaBoost": AdaBoostClassifier(
        TREE(max_depth=3), n_estimators=600, learning_rate=0.05
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.01, subsample=0.7
    ),
    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=100,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=1000, learning_rate=0.01, max_depth=3, subsample=0.7,
        tree_method="hist", n_jobs=-1, verbosity=0,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=600, learning_rate=0.01, num_leaves=15,
        min_child_samples=50, n_jobs=-1, verbose=-1,
    ),
}
MODELS = [SOL, *CLASSIFIERS]

TREE_GRID = {
    "max_depth": [None, 3, 5, 8, 12, 16, 24],
    "min_samples_leaf": [1, 5, 10, 20, 50],
    "criterion": ["gini", "entropy"],
    "class_weight": CW,
}
FOREST_GRID = {
    "n_estimators": [300, 600],
    "max_depth": [None, 10, 20, 30],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2", 0.5],
    "class_weight": [None, "balanced", "balanced_subsample"],
}
GRIDS = {
    "Logistic Regression": {
        "C": [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100],
        "l1_ratio": [0.0, 1.0],
        "class_weight": CW,
    },
    "Linear Discriminant Analysis": [
        {"solver": ["svd"], "shrinkage": [None]},
        {
            "solver": ["lsqr", "eigen"],
            "shrinkage": [None, "auto", 0.1, 0.5, 0.9],
        },
    ],
    "Quadratic Discriminant Analysis": {
        "reg_param": [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5]
    },
    "Bernoulli Naive Bayes": {
        "alpha": [0.01, 0.1, 0.5, 1, 2, 5],
        "binarize": [0.0, 0.5, 1.0],
    },
    "K-Nearest Neighbors": {
        "n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "Radius Neighbors": {
        "radius": [0.25, 0.5, 1.0, 1.5, 2.0],
        "weights": ["uniform", "distance"],
    },
    "Support Vector Machine": {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.01, 0.1, 1],
        "class_weight": CW,
    },
    "Nu-SVM": {
        "nu": [0.01, 0.03, 0.05],
        "gamma": ["scale", 0.1, 1],
        "class_weight": CW,
    },
    "Decision Tree": TREE_GRID,
    "Extra Tree": TREE_GRID,
    "Random Forest": FOREST_GRID,
    "Extra Trees": FOREST_GRID,
    "Bagging": {
        "n_estimators": [50, 100, 200],
        "max_samples": [0.5, 0.75, 1.0],
        "max_features": [0.5, 0.75, 1.0],
        "bootstrap": [True, False],
    },
    "AdaBoost": {
        "n_estimators": [100, 300, 600],
        "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
        "estimator": [TREE(max_depth=d) for d in (1, 2, 3)],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.7, 1.0],
        "min_samples_leaf": [1, 20],
    },
    "Histogram Gradient Boosting": {
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_iter": [200, 500, 1000],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 1.0],
        "class_weight": CW,
    },
    "XGBoost": {
        "n_estimators": [300, 600, 1000],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 5, 10],
        "scale_pos_weight": [1, 28],
    },
    "LightGBM": {
        "n_estimators": [300, 600, 1000],
        "num_leaves": [15, 31, 63, 127],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "min_child_samples": [10, 20, 50],
        "reg_lambda": [0.0, 1.0],
        "is_unbalance": [False, True],
    },
}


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
        "Accuracy": float((y_true == y_pred).mean()),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall": tp / (tp + fn) if tp + fn else 0.0,
        "F1-Score": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "F2-Score": 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0,
    }


def tune_models(df, X, models, trials=1000, seed=42):
    split, y = df["split"].to_numpy(), df["storm"].to_numpy()
    params = {}
    if SOL in models:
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
        params[SOL] = {**study.best_params, **study.best_trial.user_attrs}
    for name in (m for m in models if m != SOL):
        fit = split == "train"
        if name in SVM and fit.sum() > SVM_ROWS:
            keep = np.random.default_rng(seed).choice(
                np.flatnonzero(fit), SVM_ROWS, replace=False
            )
            fit = np.isin(np.arange(len(y)), keep)
        rows = fit | (split == "val")
        search = GridSearchCV(
            clone(CLASSIFIERS[name]), GRIDS[name], scoring="f1",
            cv=PredefinedSplit(np.where(fit[rows], -1, 0)),
            refit=False, n_jobs=-1, error_score=0.0,
        )
        params[name] = search.fit(X[rows], y[rows]).best_params_
    return params


def build_features(df):
    v, bz, bt = df["speed"], df["bz_gsm"], df["bt"]
    theta = np.radians(df["theta_gsm"])
    return np.column_stack([
        v, bz, bt, theta, v**2 * (-bz).clip(0),
        v**4 * (bt * np.sin(theta)) ** 2,
    ])


def fit_model(name, params, X, y, fit, seed):
    if name in SVM and fit.sum() > SVM_ROWS:
        keep = np.random.default_rng(seed).choice(
            np.flatnonzero(fit), SVM_ROWS, replace=False
        )
        fit = np.isin(np.arange(len(y)), keep)
    model = clone(CLASSIFIERS[name]).set_params(**params.get(name, {}))
    if "random_state" in model.get_params():
        model.set_params(random_state=seed)
    return model.fit(X[fit], y[fit])


def train_models(df, X, params, models=MODELS, seeds=SEEDS):
    train, test = df["split"] == "train", (df["split"] == "test").to_numpy()
    y, runs = df["storm"].to_numpy(), []
    for name in models:
        for seed in seeds:
            if name == SOL:
                model = Sol(**params[SOL]).fit(df[train])
                t0 = time.perf_counter()
                pred = model.predict(df)[0][test]
            else:
                model = fit_model(name, params, X, y, train.to_numpy(), seed)
                t0 = time.perf_counter()
                pred = model.predict(X[test])
            runs.append({
                "Seed": seed,
                "Model": name,
                "Prediction": pred,
                "Run time (s)": time.perf_counter() - t0,
                "Size (bytes)": len(pickle.dumps(model)),
            })
    return runs


def test_models(df, test, all_params, group="period", models=MODELS,
                seeds=SEEDS, warmup=24):
    tests = {
        name: part.reset_index(drop=True)
        for name, part in test.groupby(group)
    }
    runs = []
    for source, part in df.groupby(group):
        part = part.reset_index(drop=True)
        train = (part["split"] == "train").to_numpy()
        y, params = part["storm"].to_numpy(), all_params[source]
        scaler = StandardScaler().fit(build_features(part)[train])
        X = scaler.transform(build_features(part))
        for name in models:
            for seed in seeds:
                if name == SOL:
                    model = Sol(**params[SOL]).fit(part[train])
                else:
                    model = fit_model(name, params, X, y, train, seed)
                size = len(pickle.dumps(model))
                for target, rows in tests.items():
                    t0 = time.perf_counter()
                    if name == SOL:
                        pred = model.predict(rows)[0]
                    else:
                        pred = model.predict(
                            scaler.transform(build_features(rows))
                        )
                    seconds = time.perf_counter() - t0
                    keep = np.arange(len(rows)) >= warmup
                    runs.append({
                        "Train": source,
                        "Test": target,
                        "Seed": seed,
                        "Model": name,
                        "Run time (s)": seconds,
                        "Size (bytes)": size,
                        **evaluate_predictions(
                            rows["storm"].to_numpy()[keep],
                            np.asarray(pred)[keep],
                        ),
                    })
    return pd.DataFrame(runs)


class ModelTrain:
    def __init__(self, group=None, models=MODELS, trials=1000, seeds=SEEDS,
                 tune_classifiers=False):
        self.group, self.models, self.trials = group, list(models), trials
        self.seeds, self.tune_classifiers = list(seeds), tune_classifiers

    def run(self, df):
        df = split_data(df, self.group)
        results, all_params = [], {}
        for group, part in df.groupby(self.group) if self.group else [
            (None, df)
        ]:
            part = part.reset_index(drop=True)
            X = build_features(part)
            X = StandardScaler().fit(X[part["split"] == "train"]).transform(X)
            tune = [
                m for m in self.models if m == SOL or self.tune_classifiers
            ]
            params = all_params[group] = tune_models(
                part, X, tune, self.trials
            )
            y_test = part.loc[part["split"] == "test", "storm"]
            for run in train_models(part, X, params, self.models, self.seeds):
                scores = evaluate_predictions(y_test, run.pop("Prediction"))
                results.append({"Group": group, **run, **scores})
        return pd.DataFrame(results), all_params
