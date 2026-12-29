import pytest

from agent_eval.stats import bootstrap_interval, sign_test


def test_interval_contains_the_mean_and_is_repeatable():
    values = [1.0] * 15 + [0.0] * 5
    low, high = bootstrap_interval(values)
    assert low < 0.75 < high
    assert (low, high) == bootstrap_interval(values)


def test_interval_is_narrower_with_more_tasks():
    small, large = bootstrap_interval([1.0, 0.0] * 10), bootstrap_interval([1.0, 0.0] * 100)
    assert large[1] - large[0] < small[1] - small[0]


def test_interval_needs_data():
    with pytest.raises(ValueError):
        bootstrap_interval([])


@pytest.mark.parametrize(("wins", "losses", "p"), [(0, 0, 1.0), (5, 0, 0.0625), (3, 3, 1.0), (1, 7, 0.0703125)])
def test_sign_test_known_values(wins, losses, p):
    assert sign_test(wins, losses) == pytest.approx(p)
