import numpy as np
import pandas as pd

from ...utils.constants import STORM_THRESHOLD

HORIZON = 24


def build_target(
        data: pd.DataFrame,
        observed: pd.DataFrame,
        horizon: int = HORIZON
    ) -> pd.DataFrame:

    data = data.copy()
    target_time = data["time"] + pd.Timedelta(hours=horizon)
    target = observed.set_index("time")["dst"].reindex(target_time).to_numpy(dtype=float)

    data["target"] = target
    data["storm"] = np.where(np.isnan(target), np.nan, (target <= STORM_THRESHOLD).astype(float))

    return data
