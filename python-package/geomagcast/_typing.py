from typing import TypedDict

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series | list[float]


class SolParams(TypedDict, total=False):
    i1: float
    i2: float
    tau: float
    d_th: float
    s1_max: float
    s2_max: float
    score: float
