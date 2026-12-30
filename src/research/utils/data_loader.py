from pathlib import Path

import pandas as pd


def load_data(
        file_path: str | Path
    ) -> pd.DataFrame:

    if Path(file_path).suffix == ".lst":
        return pd.read_csv(file_path, sep=r"\s+", header=None)

    return pd.read_csv(file_path)
