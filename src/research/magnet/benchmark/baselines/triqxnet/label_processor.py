import pandas as pd

YCOLS = ["t0", "t1"]


def process_labels(
        dst: pd.DataFrame
    ) -> pd.DataFrame:

    y = dst.copy()
    y["t0"] = y.groupby("period").dst.shift(0)
    y["t1"] = y.groupby("period").dst.shift(-1)
    return y[YCOLS]
