"""Poisson model unit tests: grid normalization and shrinkage known values."""

import numpy as np
import pytest
from scipy.stats import skellam

from clv.baselines import poisson_grid_probs, shrunk_rate


def test_grid_sums_to_one():
    for lam_h, lam_a in [(0.2, 0.2), (1.35, 1.1), (3.0, 0.5), (6.0, 6.0)]:
        p_h, p_d, p_a = poisson_grid_probs(lam_h, lam_a)
        assert p_h + p_d + p_a == pytest.approx(1.0, abs=1e-12)
        assert min(p_h, p_d, p_a) >= 0.0


def test_grid_symmetry():
    # Equal rates: home and away win probabilities must be identical.
    p_h, p_d, p_a = poisson_grid_probs(1.4, 1.4)
    assert p_h == pytest.approx(p_a, abs=1e-12)


def test_grid_against_skellam():
    # For modest lambdas the 0-10 truncation is negligible; the goal-difference
    # distribution of two independent Poissons is Skellam.
    lam_h, lam_a = 1.5, 1.2
    p_h, p_d, p_a = poisson_grid_probs(lam_h, lam_a)
    assert p_d == pytest.approx(skellam.pmf(0, lam_h, lam_a), abs=1e-6)
    assert p_h == pytest.approx(1 - skellam.cdf(0, lam_h, lam_a), abs=1e-6)


def test_stronger_attack_raises_win_prob():
    p_h_base, _, _ = poisson_grid_probs(1.5, 1.2)
    p_h_strong, _, _ = poisson_grid_probs(2.2, 1.2)
    assert p_h_strong > p_h_base


def test_shrunk_rate_known_value():
    # weights [1, 1], values [2, 4], g_bar 1.5, k=10:
    # (1*2 + 1*4 + 10*1.5) / (1 + 1 + 10) = 21 / 12 = 1.75
    got = shrunk_rate(np.array([1.0, 1.0]), np.array([2.0, 4.0]), g_bar=1.5, k=10.0)
    assert got == pytest.approx(1.75)


def test_shrunk_rate_no_data_returns_league_mean():
    got = shrunk_rate(np.array([]), np.array([]), g_bar=1.4, k=10.0)
    assert got == pytest.approx(1.4)


def test_shrunk_rate_heavy_data_approaches_sample_mean():
    w = np.ones(10_000)
    v = np.full(10_000, 2.5)
    got = shrunk_rate(w, v, g_bar=1.0, k=10.0)
    assert got == pytest.approx(2.5, abs=0.01)
