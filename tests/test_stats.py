"""Hand-computed tests for the cluster-robust OLS added in v3."""

import numpy as np
import pytest

from clv.stats import ols_cluster


def test_ols_exact_fit_zero_se():
    # y = 2x exactly: slope recovered exactly, residuals zero, SEs zero.
    x = np.array([0.0, 1.0, 2.0, 3.0])
    X = np.column_stack([np.ones(4), x])
    y = 2.0 * x
    res = ols_cluster(y, X, clusters=np.array([0, 0, 1, 1]))
    assert res["beta"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["beta"][1] == pytest.approx(2.0)
    assert res["se"] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_ols_cluster_mean_only_hand_example():
    # Mean-only regression, two clusters of two: y = (0,0,2,2).
    # beta = ybar = 1; residuals (-1,-1,1,1); cluster score sums (-2, +2);
    # meat = 8; (X'X)^-1 = 1/4; G/(G-1) = 2:
    # var = (1/4) * 8 * (1/4) * 2 = 1 -> SE = 1.
    y = np.array([0.0, 0.0, 2.0, 2.0])
    X = np.ones((4, 1))
    res = ols_cluster(y, X, clusters=np.array(["a", "a", "b", "b"]))
    assert res["beta"][0] == pytest.approx(1.0)
    assert res["se"][0] == pytest.approx(1.0)
    assert res["ci_lo"][0] == pytest.approx(1.0 - 1.959963984540054)
    assert res["ci_hi"][0] == pytest.approx(1.0 + 1.959963984540054)
    assert res["n"] == 4 and res["n_clusters"] == 2


def test_ols_cluster_vs_iid_when_singleton_clusters():
    # With one observation per cluster the meat is sum e_i^2 x_i x_i' -- the
    # HC0 sandwich times G/(G-1). Hand example, mean-only: y = (0, 2, 4):
    # residuals (-2, 0, 2); meat = 8; (1/3)*8*(1/3)*(3/2) = 4/3.
    y = np.array([0.0, 2.0, 4.0])
    X = np.ones((3, 1))
    res = ols_cluster(y, X, clusters=np.array([0, 1, 2]))
    assert res["beta"][0] == pytest.approx(2.0)
    assert res["se"][0] == pytest.approx(np.sqrt(4.0 / 3.0))


def test_ols_cluster_slope_hand_example():
    # Two clusters with a pure cluster-level intercept shift:
    # cluster a: (x=0, y=1), (x=1, y=3); cluster b: (x=0, y=-1), (x=1, y=1).
    # OLS: slope 2, intercept 0; residuals (1, 1, -1, -1).
    # X'X = [[4, 2], [2, 2]], inv = [[0.5, -0.5], [-0.5, 1.0]].
    # Cluster score sums: a: (2, 1); b: (-2, -1) -> meat = [[8, 4], [4, 2]].
    # Sandwich: inv @ meat @ inv = [[0.5, 0], [0, 0]]; x G/(G-1)=2 ->
    # [[1, 0], [0, 0]]. The slope SE is exactly 0 -- both clusters share the
    # within-cluster slope 2, so all noise loads on the intercept (SE 1).
    x = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([1.0, 3.0, -1.0, 1.0])
    X = np.column_stack([np.ones(4), x])
    res = ols_cluster(y, X, clusters=np.array([0, 0, 1, 1]))
    assert res["beta"] == pytest.approx([0.0, 2.0])
    assert res["se"] == pytest.approx([1.0, 0.0], abs=1e-12)
