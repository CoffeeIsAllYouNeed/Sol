import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .feature_calculator import calculate_features

INIT_FEATURES = ["bx_gsm", "by_gsm", "bz_gsm", "theta_gsm", "bt", "density", "speed", "temperature"]


def solar_wind_preprocessing(solar_wind, features=None):
    solar_wind.loc[:, "temperature"] = np.log(solar_wind["temperature"] + 1)
    solar_wind.loc[:, "speed"] = np.sqrt(solar_wind["speed"])
    if features is not None:
        solar_wind = solar_wind.loc[:, features]
    return solar_wind


def split_data_in_chunks(data, time_lenght=pd.to_timedelta(7, unit="d")):
    one_minute = pd.to_timedelta(1, unit="m")
    for timestep in data.index.ceil("h").unique():
        if timestep < time_lenght:
            continue
        yield timestep, data.loc[timestep - time_lenght: timestep - one_minute, :]


def from_chunks_to_dataframe(chunks, n_jobs=8):
    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(calculate_features)(datastep, timestep)
                                                for timestep, datastep in chunks))


def split_into_period(data, features, n_jobs=8):
    output_data = []
    for period, period_data in data.groupby("period"):
        chunks = split_data_in_chunks(period_data.loc[:, features])
        fe_data = from_chunks_to_dataframe(chunks, n_jobs=n_jobs)
        fe_data.loc[:, "period"] = period
        output_data.append(fe_data)
    return pd.concat(output_data, ignore_index=True, axis=0)
