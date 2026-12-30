import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geomagcast.core import calculate_terms
from geomagcast.training import find_label_ends, retune_hourly
from geomagcast.training import tune as tune_sol

from ..utils.data_splitter import split_data
from ..utils.evaluator import evaluate_forecast
from ..utils.plotter import plot_case_study
from ..utils.theta_calculator import calculate_theta
from .utils.case_window_selector import select_case_window
from .utils.omni_columns_renamer import rename_omni_columns
from .utils.omni_fill_remover import remove_fill_values
from .utils.target_builder import HORIZON, build_target
from .utils.time_builder import build_time

OMNI_COLUMNS = ["year", "doy", "hour", "B_t_nT", "B_x_gsm_nT", "B_y_gsm_nT", "B_z_gsm_nT", "V_kms", "Dst_nT"]
FEATURES = ["speed", "bz_gsm", "bt", "theta_gsm"]
TUNE_END = pd.Timestamp("2022-01-01")
SEED = 42


def load_omni(
        omni_path: str | Path
    ) -> pd.DataFrame:

    data = pd.read_csv(omni_path, sep=r"\s+", header=None, names=OMNI_COLUMNS)
    data = rename_omni_columns(data)
    data = remove_fill_values(data)
    data = build_time(data)
    return calculate_theta(data)


def tune_initial(
        data: pd.DataFrame
    ) -> dict[str, float]:

    history = data[(data["time"] < TUNE_END).to_numpy()].dropna(subset=["storm", "target"])
    history = history.assign(dst=history["target"].shift(HORIZON)).dropna(subset=["dst"])
    tune_data, validation_data, _ = split_data(history)

    return tune_sol(tune_data, validation_data, seed=SEED, horizon=HORIZON)


def run_case_study(
        omni_path: str | Path,
        output_folder: str | Path
    ) -> dict:

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    observed = load_omni(omni_path)
    data = observed.dropna(subset=FEATURES).reset_index(drop=True)
    data = build_target(data, observed)

    initial = tune_initial(data)
    term_1, term_2 = calculate_terms(data)
    term_1, term_2 = term_1 / initial["s1_max"], term_2 / initial["s2_max"]

    window = select_case_window(data)
    rows = np.flatnonzero(window)
    disturbance, d_th = retune_hourly(term_1, term_2, data["storm"].to_numpy(dtype=float),
                                      data["target"].to_numpy(dtype=float), find_label_ends(data["time"], HORIZON),
                                      initial, rows)

    y_true = data["storm"].to_numpy(dtype=float)[rows]
    y_pred = disturbance[rows] >= d_th[rows]
    result = {
        "initial_parameters": initial,
        "forecast_hours": int(len(rows)),
        "storm_hours": int(y_true.sum()),
        **evaluate_forecast(y_true, y_pred),
        "mean_d_th": float(np.mean(d_th[rows])),
    }

    plot_case_study(data.assign(disturbance=disturbance), output_folder / "case24_wide.pdf", horizon=HORIZON)
    (output_folder / "starlink_result.json").write_text(json.dumps(result, indent=1))

    return result


if __name__ == "__main__":
    print(json.dumps(run_case_study(sys.argv[1], sys.argv[2]), indent=1))
