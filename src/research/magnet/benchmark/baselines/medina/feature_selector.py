import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .deep_net import SimpleDeepNet
from .net_trainer import TARGET, predict_net

IGNORE_FEATURES = ["timedelta", "period", "t0", "t1"]


def rmse(target, yhat):
    return np.sqrt(np.square(np.asarray(target) - np.asarray(yhat)).mean())


def get_features(
        data: pd.DataFrame
    ) -> list[str]:

    return sorted([feature for feature in data.columns if feature not in IGNORE_FEATURES])


def permutation_importance(
        model: SimpleDeepNet,
        data: pd.DataFrame,
        features: list[str]
    ) -> pd.DataFrame:

    base_score = rmse(data[TARGET], predict_net(model, data, features))
    fi = []

    for feature in features:
        permuted_data = data.copy()
        permuted_data[feature] = np.random.permutation(permuted_data[feature])
        feature_score = rmse(data[TARGET], predict_net(model, permuted_data, features))
        fi.append({"feature": feature, "score": feature_score, "importance": feature_score - base_score})

    fi = pd.DataFrame(fi)
    fi.sort_values(by="importance", inplace=True, ascending=False)
    fi.reset_index(drop=True, inplace=True)
    return fi


def lgbm_importance(
        model: LGBMRegressor,
        features: list[str]
    ) -> pd.DataFrame:

    fi = pd.DataFrame({"feature": features, "importance": np.abs(model.feature_importances_)})
    fi.sort_values(by="importance", ascending=False, inplace=True)
    fi.reset_index(drop=True, inplace=True)
    return fi


def select_features(
        fi: pd.DataFrame,
        threshold: float
    ) -> list[str]:

    return list(fi["feature"][fi["importance"] > threshold])
