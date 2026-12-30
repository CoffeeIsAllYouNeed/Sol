import pytest

from research.utils.evaluator import evaluate_forecast


def test_counts_and_scores():
    scores = evaluate_forecast([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert (scores["tp"], scores["fn"], scores["fp"], scores["tn"]) == (2, 1, 1, 1)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["f2"] == pytest.approx(10 / 15)


def test_no_storms_gives_zero_scores():
    scores = evaluate_forecast([0, 0], [0, 0])
    assert scores["recall"] == 0.0
    assert scores["f2"] == 0.0
