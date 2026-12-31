import numpy as np
import pandas as pd

from geomagcast import Sol, __version__


def make_data(hours: int = 400) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"speed": 400 + 100 * rng.random(hours), "bz_gsm": rng.normal(-1, 4, hours),
                      "bx_gsm": rng.normal(0, 3, hours), "by_gsm": rng.normal(0, 3, hours),
                      "bt": 5 + rng.random(hours)})
    return X, rng.normal(-25, 15, hours).round()


def test_fit_sets_all_parameters():
    X, y = make_data()
    model = Sol(n_trials=5).fit(X, y)
    assert {"i1", "i2", "tau", "d_th", "s1_max", "s2_max"} <= set(model.params_)
    assert -1 <= model.params_["i1"] <= 1 and 15 <= model.params_["tau"] <= 20


def test_predict_gives_one_alert_per_hour():
    X, y = make_data()
    model = Sol(n_trials=5).fit(X, y)
    storms = model.predict(X)
    assert storms.shape == (len(X),)
    assert set(np.unique(storms)) <= {0, 1}


def test_same_seed_gives_same_parameters():
    X, y = make_data()
    first = Sol(n_trials=5, seed=42).fit(X, y).params_
    second = Sol(n_trials=5, seed=42).fit(X, y).params_
    assert first == second


def test_version_is_read():
    assert __version__ == "0.1.2"
