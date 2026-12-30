import pandas as pd

YCOLS = ["t0", "t1"]


def process_labels(
        dst: pd.DataFrame
    ) -> pd.DataFrame:

    y = dst.copy()
    y["t1"] = y.groupby("period").dst.shift(-1)
    y.columns = YCOLS
    return y
