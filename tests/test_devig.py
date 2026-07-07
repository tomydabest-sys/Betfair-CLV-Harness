"""De-vig unit tests: sums to 1, known values, fair odds longer than quoted."""

import numpy as np
import pytest

from clv.devig import devig


def test_probs_sum_to_one():
    p_h, p_d, p_a, _ = devig(2.10, 3.40, 3.80)
    assert abs(p_h + p_d + p_a - 1.0) < 1e-12


def test_known_value_example():
    # Odds 2.0 / 4.0 / 4.0 -> q = 0.5, 0.25, 0.25 -> booksum exactly 1.0
    p_h, p_d, p_a, booksum = devig(2.0, 4.0, 4.0)
    assert booksum == pytest.approx(1.0)
    assert p_h == pytest.approx(0.5)
    assert p_d == pytest.approx(0.25)
    assert p_a == pytest.approx(0.25)


def test_known_value_with_vig():
    # Odds 1.8 / 3.6 / 4.5: q = 5/9, 5/18, 2/9; booksum = 19/18
    p_h, p_d, p_a, booksum = devig(1.8, 3.6, 4.5)
    assert booksum == pytest.approx(19 / 18)
    assert p_h == pytest.approx((5 / 9) / (19 / 18))
    assert p_d == pytest.approx((5 / 18) / (19 / 18))
    assert p_a == pytest.approx((2 / 9) / (19 / 18))


def test_fair_odds_not_shorter_than_quoted():
    # With positive vig, de-vigged fair odds are strictly longer than quoted.
    p_h, p_d, p_a, booksum = devig(2.05, 3.30, 3.90)
    assert booksum > 1.0
    for p, o in [(p_h, 2.05), (p_d, 3.30), (p_a, 3.90)]:
        assert 1.0 / p > o


def test_vectorized_and_nan_propagation():
    o_h = np.array([2.0, np.nan])
    o_d = np.array([4.0, 3.0])
    o_a = np.array([4.0, 3.0])
    p_h, p_d, p_a, booksum = devig(o_h, o_d, o_a)
    assert p_h[0] == pytest.approx(0.5)
    assert np.isnan(p_h[1]) and np.isnan(booksum[1])


def test_booksum_anomaly_halts():
    with pytest.raises(AssertionError):
        devig(1.2, 1.2, 1.2)  # booksum 2.5: data anomaly must HALT
