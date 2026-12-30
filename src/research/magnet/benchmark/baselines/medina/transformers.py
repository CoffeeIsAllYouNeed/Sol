import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def get_numeric_features(data):
    return [feature for feature, values in data.items() if is_numeric_dtype(values)]


class Normalize(BaseEstimator, TransformerMixin):
    def __init__(self, drop_features=["timedelta", "t0", "t1", "period"]):
        self.drop_features = drop_features
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        self.features = [f for f in X.columns if f not in self.drop_features]
        self.scaler = self.scaler.fit(X.loc[:, self.features])
        return self

    def transform(self, X):
        X.loc[:, self.features] = self.scaler.transform(X.loc[:, self.features])
        return X


class ToDtype(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.features = get_numeric_features(X)

    def transform(self, X):
        X[self.features] = X[self.features].astype(np.float32)
        return X


class FillNaN(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        numeric_features = get_numeric_features(X)
        self.fill_values = {feature: values.median()
                            for feature, values in X[numeric_features].items()
                            if values.isna().any()}
        return self

    def transform(self, X):
        return X.fillna(self.fill_values)


class MakeSureFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.features = X.columns
        return self

    def transform(self, X):
        return X.assign(**{f: np.nan for f in self.features if f not in X})


class FeaturePipeline:
    def __init__(self, steps):
        self.steps = steps

    def fit(self, X, y=None):
        for _, step in self.steps[:-1]:
            X = step.fit(X).transform(X)
        self.steps[-1][1].fit(X)
        return self

    def transform(self, X):
        for _, step in self.steps:
            X = step.transform(X)
        return X


def build_pipeline() -> FeaturePipeline:
    return FeaturePipeline(steps=[("make_sure_features", MakeSureFeatures()),
                                  ("fillnan", FillNaN()),
                                  ("normalize", Normalize()),
                                  ("to_float32", ToDtype())])
