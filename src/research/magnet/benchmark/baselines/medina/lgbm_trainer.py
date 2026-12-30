import pandas as pd
from lightgbm import LGBMRegressor


def train_lgbm(
        train_data: pd.DataFrame,
        features: list[str],
        experiment: dict,
        seed: int | None = None
    ) -> tuple[LGBMRegressor, LGBMRegressor]:

    parameters = dict(experiment["parameters"])
    if seed is not None:
        parameters["random_state"] = seed

    model_h0 = LGBMRegressor(**parameters)
    model_h0.fit(train_data.loc[:, features], train_data.loc[:, "t0"])
    model_h1 = LGBMRegressor(**parameters)
    model_h1.fit(train_data.loc[:, features], train_data.loc[:, "t1"])

    return model_h0, model_h1
