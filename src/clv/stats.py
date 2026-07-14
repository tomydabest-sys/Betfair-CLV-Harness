"""Statistical treatment (spec section 7): bootstrap CIs, LOSO jackknife,
required-n heuristic, multiclass log-loss.

All bootstraps are percentile bootstraps of the mean with B=10,000 and a
fixed seed (42) for byte-identical reruns.
"""

import numpy as np
import pandas as pd

from clv import N_BOOTSTRAP, SEED

MIN_N_FOR_CI = 30
_CHUNK = 1_000


def bootstrap_mean_ci(values, clusters=None, n_boot=N_BOOTSTRAP, seed=SEED):
    """95% percentile-bootstrap CI of the mean.

    With ``clusters=None`` rows are resampled iid. Otherwise whole clusters
    are resampled with replacement (the resampled mean is computed from
    per-cluster sums and counts, which is exact for the mean and fast).
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if clusters is None:
        labels = np.arange(n)
    else:
        labels = pd.factorize(np.asarray(clusters))[0]
    n_clusters = int(labels.max()) + 1
    sums = np.bincount(labels, weights=values)
    counts = np.bincount(labels).astype(float)

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    pos = 0
    while pos < n_boot:
        m = min(_CHUNK, n_boot - pos)
        draw = rng.integers(0, n_clusters, size=(m, n_clusters))
        means[pos : pos + m] = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
        pos += m
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def loso_jackknife(values, seasons):
    """Leave-one-season-out stability read.

    Returns (per_season_means, loo_min, loo_max): per-season means of the
    metric, and the min/max of the mean recomputed with each season excluded.
    """
    values = np.asarray(values, dtype=float)
    seasons = np.asarray(seasons)
    total_sum, total_n = values.sum(), len(values)

    per_season = {}
    loo = {}
    for s in sorted(set(seasons)):
        mask = seasons == s
        s_sum, s_n = values[mask].sum(), int(mask.sum())
        per_season[s] = s_sum / s_n
        if total_n > s_n:
            loo[s] = (total_sum - s_sum) / (total_n - s_n)
    if not loo:
        return per_season, float("nan"), float("nan")
    return per_season, min(loo.values()), max(loo.values())


def required_n(edge: float) -> float:
    """~80%-power sample-size heuristic for a mean edge of size |edge|."""
    if edge == 0 or not np.isfinite(edge):
        return float("inf")
    return (1.4 / abs(edge)) ** 2


def log_loss(probs: np.ndarray, outcome_idx: np.ndarray) -> float:
    """Multiclass log-loss; probs is (n, 3) for H/D/A, outcome_idx in {0,1,2}."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-15, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(outcome_idx)), outcome_idx])))


def binary_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Binary log-loss for the 2-way markets; p = P(side 0), y = 1 if side 0 won."""
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1.0 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


_Z_975 = 1.959963984540054  # standard normal 97.5% quantile


def ols_cluster(y, X, clusters):
    """OLS with Liang-Zeger cluster-robust standard errors (v3).

    Sandwich covariance ``(X'X)^-1 [sum_g (X_g' e_g)(X_g' e_g)'] (X'X)^-1``
    with the G/(G-1) small-sample factor. 95% CIs use the normal quantile --
    appropriate here, where clusters are fixture weeks and G is in the
    hundreds. Fully deterministic (no resampling).

    Returns a dict with beta, se, ci_lo, ci_hi (arrays over columns of X),
    n and n_clusters.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    labels = pd.factorize(np.asarray(clusters))[0]
    n_clusters = int(labels.max()) + 1

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta

    scores = X * resid[:, None]
    cluster_sums = np.zeros((n_clusters, X.shape[1]))
    np.add.at(cluster_sums, labels, scores)
    meat = cluster_sums.T @ cluster_sums
    cov = xtx_inv @ meat @ xtx_inv * (n_clusters / (n_clusters - 1))
    se = np.sqrt(np.diag(cov))

    return {
        "beta": beta,
        "se": se,
        "ci_lo": beta - _Z_975 * se,
        "ci_hi": beta + _Z_975 * se,
        "n": len(y),
        "n_clusters": n_clusters,
    }
