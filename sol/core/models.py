import pickle
import random
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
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
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.svm import SVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from xgboost import XGBClassifier

from .metrics import scores

SOL = "Sol Algorithm"
SEEDS = [7, 42, 91, 256, 813, 1024, 2025, 3407, 5821, 9137]
SVM_ROWS = 20000
SVM_MODELS = ("Support Vector Machine", "Nu-SVM")
METRICS = [
    "Accuracy",
    "F1-Score",
    "Precision",
    "Recall",
    "Avg. Run Time",
    "Avg. Space",
]

HYPERPARAMETERS = {
    "Logistic Regression": {"C": 0.01, "class_weight": None, "penalty": "l1"},
    "Linear Discriminant Analysis": {"shrinkage": 0.5, "solver": "lsqr"},
    "Quadratic Discriminant Analysis": {"reg_param": 0.0},
    "Bernoulli Naive Bayes": {"alpha": 0.01, "binarize": 1.0},
    "K-Nearest Neighbours": {
        "n_neighbors": 7,
        "p": 1,
        "weights": "distance",
    },
    "Radius Neighbours": {"radius": 0.5, "weights": "distance"},
    "Support Vector Machine": {"C": 100, "class_weight": None, "gamma": 0.1},
    "Nu-SVM": {"class_weight": None, "gamma": 1, "nu": 0.05},
    "Decision Tree": {
        "class_weight": None,
        "criterion": "entropy",
        "max_depth": None,
        "min_samples_leaf": 50,
    },
    "Extra Tree": {
        "class_weight": None,
        "criterion": "gini",
        "max_depth": 12,
        "min_samples_leaf": 5,
    },
    "Random Forest": {
        "class_weight": "balanced_subsample",
        "max_depth": 30,
        "max_features": "sqrt",
        "min_samples_leaf": 5,
        "n_estimators": 300,
    },
    "Extra Trees": {
        "class_weight": "balanced",
        "max_depth": None,
        "max_features": 0.5,
        "min_samples_leaf": 2,
        "n_estimators": 300,
    },
    "Bagging": {
        "bootstrap": False,
        "max_features": 1.0,
        "max_samples": 0.5,
        "n_estimators": 200,
    },
    "AdaBoost": {
        "estimator": DecisionTreeClassifier(max_depth=3),
        "learning_rate": 0.05,
        "n_estimators": 600,
    },
    "Gradient Boosting": {
        "learning_rate": 0.01,
        "max_depth": 3,
        "min_samples_leaf": 1,
        "n_estimators": 300,
        "subsample": 0.7,
    },
    "Histogram Gradient Boosting": {
        "class_weight": None,
        "l2_regularization": 0.0,
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 100,
    },
    "XGBoost": {
        "colsample_bytree": 1.0,
        "learning_rate": 0.01,
        "max_depth": 3,
        "min_child_weight": 1,
        "n_estimators": 1000,
        "scale_pos_weight": 1,
        "subsample": 0.7,
    },
    "LightGBM": {
        "colsample_bytree": 1.0,
        "is_unbalance": False,
        "learning_rate": 0.01,
        "min_child_samples": 50,
        "n_estimators": 600,
        "num_leaves": 15,
        "reg_lambda": 0.0,
        "subsample": 1.0,
    },
}

ESTIMATORS = {
    "Logistic Regression": lambda s: LogisticRegression(
        solver="saga", max_iter=5000, random_state=s
    ),
    "Linear Discriminant Analysis": lambda s: LinearDiscriminantAnalysis(),
    "Quadratic Discriminant Analysis": (
        lambda s: QuadraticDiscriminantAnalysis()
    ),
    "Bernoulli Naive Bayes": lambda s: BernoulliNB(),
    "K-Nearest Neighbours": lambda s: KNeighborsClassifier(n_jobs=-1),
    "Radius Neighbours": lambda s: RadiusNeighborsClassifier(
        outlier_label="most_frequent", n_jobs=-1
    ),
    "Support Vector Machine": lambda s: SVC(kernel="rbf", random_state=s),
    "Nu-SVM": lambda s: NuSVC(kernel="rbf", random_state=s),
    "Decision Tree": lambda s: DecisionTreeClassifier(random_state=s),
    "Extra Tree": lambda s: ExtraTreeClassifier(random_state=s),
    "Random Forest": lambda s: RandomForestClassifier(
        random_state=s, n_jobs=-1
    ),
    "Extra Trees": lambda s: ExtraTreesClassifier(random_state=s, n_jobs=-1),
    "Bagging": lambda s: BaggingClassifier(random_state=s, n_jobs=-1),
    "AdaBoost": lambda s: AdaBoostClassifier(random_state=s),
    "Gradient Boosting": lambda s: GradientBoostingClassifier(random_state=s),
    "Histogram Gradient Boosting": (
        lambda s: HistGradientBoostingClassifier(random_state=s)
    ),
    "XGBoost": lambda s: XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
        random_state=s,
    ),
    "LightGBM": lambda s: LGBMClassifier(
        subsample_freq=1, n_jobs=-1, verbose=-1, random_state=s
    ),
}

CLASSIFIERS = list(HYPERPARAMETERS)


def build(name, seed):
    model = ESTIMATORS[name](seed)
    model.set_params(**HYPERPARAMETERS[name])
    return model


def row(seed, name, y_true, y_pred, run_time, size):
    s = scores(y_true, y_pred)
    return {
        "Seed": seed,
        "Model": name,
        "Accuracy": s["Accuracy"],
        "F1-Score": s["F1"],
        "Precision": s["Precision"],
        "Recall": s["Recall"],
        "Avg. Run Time": run_time,
        "Avg. Space": size / 1e6,
    }


def run_sol(sol, data, seeds=SEEDS):
    test = data.mask["test"]
    rows = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        pred = sol.predict(data.e_y, data.eps_c, data.period)
        run_time = time.perf_counter() - t0
        size = len(pickle.dumps(sol))
        rows.append(row(seed, SOL, data.y[test], pred[test], run_time, size))
    return rows


def run_classifier(name, data, seeds=SEEDS):
    train, test = data.mask["train"], data.mask["test"]
    x_tr, y_tr = data.X[train], data.y[train]
    x_te, y_te = data.X[test], data.y[test]
    rows = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        x_fit, y_fit = x_tr, y_tr
        if name in SVM_MODELS and len(x_tr) > SVM_ROWS:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(x_tr), SVM_ROWS, replace=False)
            x_fit, y_fit = x_tr[idx], y_tr[idx]
        model = build(name, seed)
        model.fit(x_fit, y_fit)
        t0 = time.perf_counter()
        pred = model.predict(x_te)
        run_time = time.perf_counter() - t0
        size = len(pickle.dumps(model))
        rows.append(row(seed, name, y_te, pred, run_time, size))
    return rows
