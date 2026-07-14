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


# ---------------------------------------------------------------------------
# Shin de-vig (v3)
# ---------------------------------------------------------------------------

from clv.devig import shin_devig  # noqa: E402


def test_shin_sums_to_one():
    p_h, p_d, p_a, _, _ = shin_devig(2.10, 3.40, 3.80)
    assert abs(p_h + p_d + p_a - 1.0) < 1e-12


def test_shin_known_value_symmetric():
    # Hand-derivable case: symmetric odds O each, q = 1/O, B = 3q.
    # Symmetry forces p_i = 1/3; substituting into Shin's formula gives
    # q = z + (1 - z)/3, i.e. z = (B - 1)/2 exactly.
    # O = 2.85 = 57/20: B = 60/57 = 20/19, z = 1/38.
    p_h, p_d, p_a, booksum, z = shin_devig(2.85, 2.85, 2.85)
    assert booksum == pytest.approx(20 / 19)
    assert z == pytest.approx(1 / 38, abs=1e-12)
    for p in (p_h, p_d, p_a):
        assert p == pytest.approx(1 / 3, abs=1e-12)


def test_shin_fair_odds_reduce_to_raw():
    # Booksum exactly 1: no vig to explain, z = 0, probabilities are raw --
    # and Shin equals multiplicative exactly.
    p_h, p_d, p_a, booksum, z = shin_devig(2.0, 4.0, 4.0)
    assert booksum == pytest.approx(1.0)
    assert z == pytest.approx(0.0, abs=1e-9)
    assert (p_h, p_d, p_a) == pytest.approx((0.5, 0.25, 0.25))


def test_shin_favourite_longshot_direction():
    # The point of Shin: vig is loaded onto longshots. Against multiplicative
    # de-vig, the favourite's probability must move UP and the longshot's
    # DOWN. Known example: strong favourite at 1.25 vs longshot at 12.0.
    o = (1.25, 6.0, 12.0)
    m_h, m_d, m_a, booksum = devig(*o)
    s_h, s_d, s_a, _, z = shin_devig(*o)
    assert booksum > 1.0 and z > 0.0
    assert s_h > m_h            # favourite up
    assert s_a < m_a            # longshot down
    # Ordering preserved.
    assert s_h > s_d > s_a


def test_shin_vectorized_and_nan_propagation():
    o_h = np.array([2.85, np.nan])
    o_d = np.array([2.85, 3.0])
    o_a = np.array([2.85, 3.0])
    p_h, _, _, booksum, z = shin_devig(o_h, o_d, o_a)
    assert p_h[0] == pytest.approx(1 / 3)
    assert np.isnan(p_h[1]) and np.isnan(booksum[1]) and np.isnan(z[1])


def test_shin_booksum_anomaly_halts():
    with pytest.raises(AssertionError):
        shin_devig(1.2, 1.2, 1.2)  # booksum 2.5: data anomaly must HALT
