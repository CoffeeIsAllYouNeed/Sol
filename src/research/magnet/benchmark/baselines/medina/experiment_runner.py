import numpy as np
import pandas as pd

from .experiments import EXPERIMENTS
from .feature_selector import get_features, lgbm_importance, permutation_importance, select_features
from .lgbm_trainer import train_lgbm
from .net_trainer import predict_net, train_net
from .transformers import FeaturePipeline, build_pipeline


def run_experiment(
        name: str,
        train_data: pd.DataFrame,
        valid_data: pd.DataFrame,
        seed: int | None = None
    ) -> dict:

    experiment = EXPERIMENTS[name]
    pipeline = build_pipeline()
    pipeline.fit(train_data.copy())
    train_data = pipeline.transform(train_data.copy())
    valid_data = pipeline.transform(valid_data.copy())
    features = get_features(train_data)

    if experiment["instance"] == "LGBM":
        model_h0, _ = train_lgbm(train_data, features, experiment, seed)
        features = select_features(lgbm_importance(model_h0, features), experiment["fi_threshold"])
        model_h0, model_h1 = train_lgbm(train_data, features, experiment, seed)
        return {"pipeline": pipeline, "features": features, "model_h0": model_h0, "model_h1": model_h1}

    model = train_net(train_data, features, experiment, seed)
    fi = permutation_importance(model, valid_data, features)
    features = select_features(fi, experiment["fi_threshold"])
    model = train_net(train_data, features, experiment, seed)
    return {"pipeline": pipeline, "features": features, "model_h0": model, "model_h1": None}


def predict_experiment(
        repo: dict,
        test_data: pd.DataFrame
    ) -> np.ndarray:

    pipeline: FeaturePipeline = repo["pipeline"]
    test_data = pipeline.transform(test_data.copy())

    if repo["model_h1"] is None:
        return predict_net(repo["model_h0"], test_data, repo["features"])[:, 0]

    return repo["model_h0"].predict(test_data.loc[:, repo["features"]])
