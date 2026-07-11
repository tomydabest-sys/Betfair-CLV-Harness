"""Multiplicative (proportional) de-vig for 3-way markets (spec section 5.1).

v1 uses multiplicative de-vig everywhere. It does not correct
favourite-longshot bias; Shin's method is the known improvement and is
deliberately out of scope (see METHODOLOGY.md).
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
