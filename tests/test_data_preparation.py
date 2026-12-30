import numpy as np
import pandas as pd
import pytest

from research.starlink.utils.omni_fill_remover import remove_fill_values
from research.starlink.utils.target_builder import build_target
from research.utils.dst_categorizer import categorize_dst
from research.utils.theta_calculator import calculate_theta


def test_storm_label_at_minus_30():
    data = categorize_dst(pd.DataFrame({"dst": [-29.0, -30.0, -31.0]}))
    assert data["storm"].tolist() == [0, 1, 1]
    assert data["dst"].tolist() == [-29.0, -30.0, -31.0]


def test_theta_points_south():
    data = calculate_theta(pd.DataFrame({"bx_gsm": [0.0], "by_gsm": [0.0], "bz_gsm": [-5.0]}))
    assert data["theta_gsm"].iloc[0] == pytest.approx(-90.0)


def test_omni_fill_values_become_nan():
    data = pd.DataFrame({"bt": [999.9], "bx_gsm": [1.0], "by_gsm": [1.0], "bz_gsm": [1.0],
                         "speed": [9999.0], "dst": [-20.0]})
    data = remove_fill_values(data)
    assert np.isnan(data["bt"].iloc[0]) and np.isnan(data["speed"].iloc[0])
    assert data["dst"].iloc[0] == -20.0


def test_target_is_dst_24_hours_later():
    time = pd.date_range("2022-02-01", periods=40, freq="h")
    observed = pd.DataFrame({"time": time, "dst": -np.arange(40.0)})
    data = build_target(observed, observed)
    assert data["target"].iloc[0] == -24.0
    assert data["storm"].iloc[6] == 1.0
    assert np.isnan(data["storm"].iloc[-1])
