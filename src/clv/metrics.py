"""CLV and ROI metrics (spec sections 5.2-5.5).

CLV (close_EV) lives in de-vigged probability space and has no commission
concept when the taken price is a bookmaker price. Realised ROI is a separate
simulation at executable prices. The two are never mixed into one number.
"""

import numpy as np


def close_ev(o_taken, p_close):
    """Expected profit per unit staked if the de-vigged close is the truth."""
    return np.asarray(p_close, dtype=float) * np.asarray(o_taken, dtype=float) - 1.0


def beat_close(o_taken, o_close):
    """1 if the taken quoted odds beat the closing quoted odds, else 0.

    Only meaningful when both prices come from the SAME source (e.g. Pinnacle
    early vs Pinnacle close). Callers must not mix sources.
    """
    return (np.asarray(o_taken, dtype=float) > np.asarray(o_close, dtype=float)).astype(float)


def effective_odds(o_quoted, commission):
    """Exchange commission adjustment: O_eff = 1 + (O - 1) * (1 - c)."""
    return 1.0 + (np.asarray(o_quoted, dtype=float) - 1.0) * (1.0 - commission)


def flat_return(o_quoted, won, commission=0.0):
    """Per-bet return at flat 1-unit stakes.

    Bookmaker prices use commission=0. Exchange prices deduct commission from
    net winnings: (O - 1) * (1 - c) on a win, -1 on a loss.
    """
    won = np.asarray(won, dtype=bool)
    win_return = (np.asarray(o_quoted, dtype=float) - 1.0) * (1.0 - commission)
    return np.where(won, win_return, -1.0)
