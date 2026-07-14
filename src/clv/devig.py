"""De-vig transforms (spec section 5.1; Shin extension in v3).

v1 uses multiplicative de-vig everywhere; it does not correct
favourite-longshot bias. ``shin_devig`` (v3) implements Shin's
insider-trading formulation as a SECOND benchmark for comparison
(``python -m clv.shin_compare``); it does not replace the multiplicative
benchmark anywhere in the committed v1/v2 results.
"""

import numpy as np

BOOKSUM_MIN = 1.00
BOOKSUM_MAX = 1.15


def devig2(o_x, o_y, check: bool = True):
    """De-vig a 2-way market (O/U, Asian handicap); returns (p_x, p_y, booksum).

    Same multiplicative treatment and booksum guard as the 3-way ``devig``.
    For Asian handicap pairs the result is the probability CONDITIONAL on the
    bet being decided (pushes return the stake and carry no information about
    either side); see METHODOLOGY for the quarter-line caveat.
    """
    o_x = np.asarray(o_x, dtype=float)
    o_y = np.asarray(o_y, dtype=float)

    q_x, q_y = 1.0 / o_x, 1.0 / o_y
    booksum = q_x + q_y

    if check:
        finite = np.isfinite(booksum)
        bad = finite & ((booksum < BOOKSUM_MIN) | (booksum > BOOKSUM_MAX))
        assert not np.any(bad), (
            f"2-way booksum outside [{BOOKSUM_MIN}, {BOOKSUM_MAX}] for {int(np.sum(bad))} "
            f"markets (min={np.nanmin(booksum):.4f}, max={np.nanmax(booksum):.4f}) -- HALT"
        )

    return q_x / booksum, q_y / booksum, booksum


def devig(o_h, o_d, o_a, check: bool = True):
    """De-vig quoted decimal odds; returns (p_h, p_d, p_a, booksum).

    Accepts scalars or numpy/pandas arrays. NaN odds propagate to NaN
    probabilities. With ``check=True`` (the default), any finite booksum
    outside [1.00, 1.15] raises AssertionError (gate G3 anomaly -> HALT).
    """
    o_h = np.asarray(o_h, dtype=float)
    o_d = np.asarray(o_d, dtype=float)
    o_a = np.asarray(o_a, dtype=float)

    q_h, q_d, q_a = 1.0 / o_h, 1.0 / o_d, 1.0 / o_a
    booksum = q_h + q_d + q_a

    if check:
        finite = np.isfinite(booksum)
        bad = finite & ((booksum < BOOKSUM_MIN) | (booksum > BOOKSUM_MAX))
        assert not np.any(bad), (
            f"booksum outside [{BOOKSUM_MIN}, {BOOKSUM_MAX}] for {int(np.sum(bad))} "
            f"markets (min={np.nanmin(booksum):.4f}, max={np.nanmax(booksum):.4f}) -- HALT"
        )

    return q_h / booksum, q_d / booksum, q_a / booksum, booksum


# ---------------------------------------------------------------------------
# Shin's de-vig (v3): the insider-trading formulation
# ---------------------------------------------------------------------------

_SHIN_BISECT_ITERS = 100  # 2^-100 interval: exact to double precision


def _shin_p(q: np.ndarray, booksum: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Shin probabilities for insider fraction z (Shin 1993; Jullien &
    Salanie 1994 inversion):

        p_i = [ sqrt(z^2 + 4 (1 - z) q_i^2 / B) - z ] / (2 (1 - z))

    where q_i = 1/O_i and B = sum(q). z = 0 reduces to multiplicative.
    """
    return (np.sqrt(z**2 + 4.0 * (1.0 - z) * q**2 / booksum) - z) / (2.0 * (1.0 - z))


def shin_devig(o_h, o_d, o_a, check: bool = True):
    """Shin de-vig for a 3-way market; returns (p_h, p_d, p_a, booksum, z).

    Solves sum_i p_i(z) = 1 for the insider fraction z by bisection with a
    fixed iteration count (deterministic, byte-identical across runs).
    sum p(0) = B / sqrt(B) = sqrt(B) >= 1 and sum p(z) is decreasing in z, so
    the root is bracketed and unique; fair odds (B = 1) give z = 0 exactly,
    reproducing the raw probabilities. NaN odds propagate. Same booksum guard
    as ``devig``.

    Relative to multiplicative de-vig, Shin shifts probability toward the
    favourite and away from longshots: p(q) is convex with p(0) = 0 and
    p'(0) = 0, so with the sum pinned to 1 there is a single crossing --
    outcomes with small q land below q/B, the largest q lands above.
    """
    o = np.stack(
        [np.asarray(o_h, dtype=float), np.asarray(o_d, dtype=float),
         np.asarray(o_a, dtype=float)], axis=-1,
    )
    scalar = o.ndim == 1
    q = 1.0 / np.atleast_2d(o)
    booksum = q.sum(axis=1, keepdims=True)

    if check:
        finite = np.isfinite(booksum[:, 0])
        bad = finite & ((booksum[:, 0] < BOOKSUM_MIN) | (booksum[:, 0] > BOOKSUM_MAX))
        assert not np.any(bad), (
            f"booksum outside [{BOOKSUM_MIN}, {BOOKSUM_MAX}] for {int(np.sum(bad))} "
            f"markets (min={np.nanmin(booksum):.4f}, max={np.nanmax(booksum):.4f}) -- HALT"
        )

    # Vectorized bisection on z in [0, hi]. For any booksum, sum p -> sum
    # q_i^2 / B < 1 as z -> 1, so hi just below 1 always brackets the root.
    lo = np.zeros_like(booksum)
    hi = np.full_like(booksum, 1.0 - 1e-9)
    with np.errstate(invalid="ignore"):
        for _ in range(_SHIN_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            too_low = _shin_p(q, booksum, mid).sum(axis=1, keepdims=True) > 1.0
            lo = np.where(too_low, mid, lo)
            hi = np.where(too_low, hi, mid)
        z = 0.5 * (lo + hi)
        p = _shin_p(q, booksum, z)
        # Remove the residual bisection error exactly (sums to 1 by
        # construction); the correction is at machine-epsilon scale.
        p = p / p.sum(axis=1, keepdims=True)
        nan_rows = ~np.isfinite(booksum[:, 0])
        p[nan_rows] = np.nan
        z = np.where(nan_rows[:, None], np.nan, z)

    if scalar:
        return (float(p[0, 0]), float(p[0, 1]), float(p[0, 2]),
                float(booksum[0, 0]), float(z[0, 0]))
    return p[:, 0], p[:, 1], p[:, 2], booksum[:, 0], z[:, 0]
