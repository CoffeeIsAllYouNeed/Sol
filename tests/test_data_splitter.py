import pandas as pd

from research.utils.data_splitter import split_data


def test_split_keeps_time_order():
    data = pd.DataFrame({"timedelta": pd.to_timedelta(range(99, -1, -1), unit="h"), "dst": range(100)})
    tune_data, validation_data, holdout_data = split_data(data)

    assert len(tune_data) == 70
    assert len(tune_data) + len(validation_data) + len(holdout_data) == 100
    assert tune_data["timedelta"].max() < validation_data["timedelta"].min()
    assert validation_data["timedelta"].max() < holdout_data["timedelta"].min()
