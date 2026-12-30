import numpy as np
import pandas as pd

from .chunk_builder import INIT_FEATURES, solar_wind_preprocessing, split_into_period
from .data_merger import create_target, merge_daily, stl_preprocessing

N_JOBS = 1


def build_features(
        magnet: dict[str, pd.DataFrame],
        n_jobs: int = N_JOBS
    ) -> pd.DataFrame:

    dst_labels = magnet["dst_labels"].reset_index()
    solar_wind = magnet["solar_wind"].reset_index()
    sunspots = magnet["sunspots"].reset_index()
    stl_pos = magnet["satellite_positions"].reset_index()

    solar_wind.set_index("timedelta", inplace=True)
    solar_wind = solar_wind_preprocessing(solar_wind)
    data = split_into_period(solar_wind, features=INIT_FEATURES, n_jobs=n_jobs)

    target = create_target(dst_labels)
    stl_pos = stl_preprocessing(stl_pos)
    sunspots["smoothed_ssn"] = np.log(sunspots["smoothed_ssn"])
    data = merge_daily(data, stl_pos)
    data = merge_daily(data, sunspots)
    data = data.merge(target, how="left", on=["period", "timedelta"])
    data.dropna(subset=["t0", "t1"], inplace=True)
    data.reset_index(inplace=True, drop=True)

    return data
