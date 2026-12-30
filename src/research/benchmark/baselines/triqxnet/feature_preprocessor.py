import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SOLAR_WIND_FEATURES = [
    "bt",
    "temperature",
    "bx_gse",
    "by_gse",
    "bz_gse",
    "phi_gse",
    "theta_gse",
    "bx_gsm",
    "by_gsm",
    "bz_gsm",
    "phi_gsm",
    "theta_gsm",
    "speed",
    "density",
]

XCOLS = (
    [col + "_mean" for col in SOLAR_WIND_FEATURES]
    + [col + "_std" for col in SOLAR_WIND_FEATURES]
    + ["smoothed_ssn"]
)


def impute_features(
        feature_df: pd.DataFrame,
        imp: SimpleImputer | None = None
    ) -> tuple[pd.DataFrame, SimpleImputer]:

    feature_df.smoothed_ssn = feature_df.smoothed_ssn.ffill()
    feature_df = feature_df.reset_index()
    cols = feature_df.columns[2:]

    if imp is None:
        imp = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
        imp.fit(feature_df[cols])

    feature_df[cols] = imp.transform(feature_df[cols])
    feature_df.timedelta = pd.to_timedelta(feature_df.timedelta)
    feature_df.set_index(["period", "timedelta"], inplace=True)

    return feature_df, imp


def aggregate_hourly(
        feature_df: pd.DataFrame,
        aggs: list[str] = ["mean", "std"]
    ) -> pd.DataFrame:

    agged = feature_df.groupby(["period", feature_df.index.get_level_values(1).floor("h")]).agg(aggs)
    agged.columns = ["_".join(x) for x in agged.columns]
    return agged


def preprocess_features(
        solar_wind: pd.DataFrame,
        sunspots: pd.DataFrame,
        scaler: StandardScaler | None = None,
        imputer: SimpleImputer | None = None,
        subset: list[str] | None = SOLAR_WIND_FEATURES
    ) -> tuple[pd.DataFrame, StandardScaler, SimpleImputer]:

    if subset:
        solar_wind = solar_wind[subset]

    hourly_features = aggregate_hourly(solar_wind).join(sunspots)

    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(hourly_features)

    normalized = pd.DataFrame(
        scaler.transform(hourly_features),
        index=hourly_features.index,
        columns=hourly_features.columns,
    )

    imputed, imputer = impute_features(normalized, imputer)
    return imputed, scaler, imputer
