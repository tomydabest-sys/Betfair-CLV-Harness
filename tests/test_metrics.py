"""Hand-computed examples for close_EV, beat-close, commission, and ROI."""

import numpy as np
import pytest

from clv.metrics import beat_close, close_ev, effective_odds, flat_return


def test_close_ev_hand_example():
    # Taken 2.20, de-vigged close probability 0.50 -> EV = 0.5*2.2 - 1 = 0.10
    assert close_ev(2.20, 0.50) == pytest.approx(0.10)
    # Taken 3.00 at close prob 0.30 -> EV = -0.10
    assert close_ev(3.00, 0.30) == pytest.approx(-0.10)
    # Fair price exactly: EV = 0
    assert close_ev(2.50, 0.40) == pytest.approx(0.0)


def test_beat_close():
    assert beat_close(2.10, 2.00) == 1.0
    assert beat_close(2.00, 2.10) == 0.0
    assert beat_close(2.00, 2.00) == 0.0  # ties do not count as beating


def test_effective_odds_commission():
    # O=3.0 at 6%: 1 + 2*0.94 = 2.88; at 2%: 1 + 2*0.98 = 2.96
    assert effective_odds(3.0, 0.06) == pytest.approx(2.88)
    assert effective_odds(3.0, 0.02) == pytest.approx(2.96)
    assert effective_odds(3.0, 0.0) == pytest.approx(3.0)


def test_flat_return_bookmaker():
    returns = flat_return(np.array([2.5, 2.5]), np.array([True, False]))
    assert returns[0] == pytest.approx(1.5)
    assert returns[1] == pytest.approx(-1.0)


def test_flat_return_exchange_commission():
    # Win at 3.0 with 6% commission: (3-1)*0.94 = 1.88; loss is -1 regardless.
    returns = flat_return(np.array([3.0, 3.0]), np.array([True, False]), commission=0.06)
    assert returns[0] == pytest.approx(1.88)
    assert returns[1] == pytest.approx(-1.0)


def test_roi_is_mean_of_returns():
    returns = flat_return(np.array([2.0, 2.0, 2.0, 2.0]), np.array([True, True, False, False]))
    assert np.mean(returns) == pytest.approx(0.0)
