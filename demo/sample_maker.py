import sys
from pathlib import Path

import pandas as pd

MAGNET_FILES = ["dst_labels", "sunspots", "solar_wind", "satellite_positions"]
SAMPLE_DAYS = 30
OMNI_YEARS = (2021, 2022)


def sample_magnet(
        source: Path,
        target: Path,
        period: str,
        days: int = SAMPLE_DAYS
    ) -> None:

    target.mkdir(parents=True, exist_ok=True)

    for name in MAGNET_FILES:
        data = pd.read_csv(source / f"{name}.csv")
        keep = (data["period"] == period) & (pd.to_timedelta(data["timedelta"]) < pd.Timedelta(days=days))
        data[keep].to_csv(target / f"{name}.csv", index=False)


def sample_omni(
        source: Path,
        target: Path,
        years: tuple[int, int] = OMNI_YEARS
    ) -> None:

    target.mkdir(parents=True, exist_ok=True)
    omni_file = sorted(source.glob("*.lst"))[0]
    lines = [line for line in omni_file.read_text().splitlines() if int(line.split()[0]) in years]
    (target / omni_file.name).write_text("\n".join(lines) + "\n")


def make_samples(
        data_folder: Path,
        demo_folder: Path
    ) -> None:

    sample_magnet(data_folder / "magnet" / "public", demo_folder / "magnet" / "public", "train_a")
    sample_magnet(data_folder / "magnet" / "private", demo_folder / "magnet" / "private", "test_a")
    sample_omni(data_folder / "omni", demo_folder / "omni")


if __name__ == "__main__":
    make_samples(Path(sys.argv[1]), Path(sys.argv[2]))
