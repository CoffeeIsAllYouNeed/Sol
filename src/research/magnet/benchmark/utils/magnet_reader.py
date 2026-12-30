from pathlib import Path

import pandas as pd

MAGNET_FILES = ["dst_labels", "sunspots", "solar_wind", "satellite_positions"]


def read_magnet(
        folder: str | Path
    ) -> dict[str, pd.DataFrame]:

    folder = Path(folder)
    magnet = {}

    for name in MAGNET_FILES:
        data = pd.read_csv(folder / f"{name}.csv")
        data["timedelta"] = pd.to_timedelta(data["timedelta"])
        magnet[name] = data.set_index(["period", "timedelta"]).sort_index()

    return magnet


def select_period(
        magnet: dict[str, pd.DataFrame],
        period: str
    ) -> dict[str, pd.DataFrame]:

    return {name: data[data.index.get_level_values("period") == period] for name, data in magnet.items()}
