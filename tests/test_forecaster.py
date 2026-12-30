import numpy as np
import pandas as pd
import pytest

from geomagcast.core import forecast_disturbance, forecast_storms

PARAMS = {"i1": 1.0, "i2": 1.0, "tau": 20.0, "s1_max": 800000.0, "s2_max": 4.096e11, "d_th": 3.0}


def make_data(rows: int) -> pd.DataFrame:
    return pd.DataFrame({"speed": [400.0] * rows, "bz_gsm": [-5.0] * rows,
                         "bt": [8.0] * rows, "theta_gsm": [-30.0] * rows})


def test_first_hour_is_sum_of_terms():
    assert forecast_disturbance(make_data(1), PARAMS)[0] == pytest.approx(2.0)


def test_previous_hour_decays():
    disturbance = forecast_disturbance(make_data(2), PARAMS)
    assert disturbance[1] == pytest.approx(2.0 + np.exp(-1 / 20) * 2.0)


def test_northward_field_gives_no_first_term():
    data = make_data(1).assign(bz_gsm=5.0)
    params = {**PARAMS, "i2": 0.0}
    assert forecast_disturbance(data, params)[0] == pytest.approx(0.0)


def test_storm_alert_at_threshold():
    assert forecast_storms(make_data(2), PARAMS).tolist() == [False, True]
