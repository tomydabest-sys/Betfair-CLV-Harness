"""Markets extension (v3) tests: 2-way de-vig, AH settlement arithmetic,
grid-derived market probabilities, loader facts, and the same no-lookahead
injection discipline as gate G6 (gate MG5)."""

import numpy as np
import pandas as pd
import pytest

from clv import DATA_RAW, SEASONS
from clv.devig import devig2
from clv.markets import (
    AH_SPEC,
    OU_SPEC,
    ah_cover_prob,
    ah_flat_return,
    ah_win_push_lose,
    margin_probs,
    market_calibration,
    market_model_probs,
    market_population,
    ou_won,
    over25_prob,
    score_grids,
)
from clv.models import ModelConfig, predict

DATA_PRESENT = all((DATA_RAW / f"E0_{s}.csv").exists() for s in SEASONS)


# ---------------------------------------------------------------------------
# devig2 -- hand-computed examples
# ---------------------------------------------------------------------------

def test_devig2_known_values():
    # Odds 1.9 / 2.0: q = 10/19, 1/2; booksum = 39/38; p = 20/39, 19/39.
    p_x, p_y, booksum = devig2(1.9, 2.0)
    assert booksum == pytest.approx(39 / 38)
    assert p_x == pytest.approx(20 / 39)
    assert p_y == pytest.approx(19 / 39)
    assert p_x + p_y == pytest.approx(1.0)


def test_devig2_fair_market_unchanged():
    # Odds 4.0 / (4/3): q = 0.25, 0.75; booksum exactly 1 -> probabilities raw.
    p_x, p_y, booksum = devig2(4.0, 4 / 3)
    assert booksum == pytest.approx(1.0)
    assert p_x == pytest.approx(0.25)
    assert p_y == pytest.approx(0.75)


def test_devig2_nan_propagation_and_halt():
    p_x, p_y, booksum = devig2(np.array([2.0, np.nan]), np.array([2.0, 2.0]))
    assert p_x[0] == pytest.approx(0.5)
    assert np.isnan(p_x[1]) and np.isnan(booksum[1])
    with pytest.raises(AssertionError):
        devig2(1.2, 1.2)  # booksum 1.67: anomaly must HALT


# ---------------------------------------------------------------------------
# AH settlement -- hand-computed cases
# ---------------------------------------------------------------------------

def test_ah_settlement_hand_cases():
    odds = 2.0

    def ret(margin, line, home=True):
        return float(ah_flat_return([margin], [line], [odds], [home])[0])

    # Half line -0.5: home wins 1-0 -> full win; draw -> full loss.
    assert ret(1, -0.5) == pytest.approx(1.0)
    assert ret(0, -0.5) == pytest.approx(-1.0)
    # Integer line -1: home by exactly 1 -> push; by 2 -> win.
    assert ret(1, -1.0) == pytest.approx(0.0)
    assert ret(2, -1.0) == pytest.approx(1.0)
    # Quarter line -0.25 = half at 0, half at -0.5: draw -> half loss.
    assert ret(0, -0.25) == pytest.approx(-0.5)
    # Quarter line -0.75 = half at -0.5, half at -1: home by 1 -> half win.
    assert ret(1, -0.75) == pytest.approx(0.5)
    # Away side mirrors: away +0.75 when home wins by 1 -> half loss.
    assert ret(1, -0.75, home=False) == pytest.approx(-0.5)
    # Away side at home line -1, draw: away wins (+1 start).
    assert ret(0, -1.0, home=False) == pytest.approx(1.0)


def test_ah_settlement_commission():
    # Exchange win with c=0.06: (2.5 - 1) * 0.94 on the winning full stake.
    r = ah_flat_return([2], [-0.5], [2.5], [True], commission=0.06)
    assert float(r[0]) == pytest.approx(1.5 * 0.94)
    # Half win keeps the push half at 0.
    r = ah_flat_return([1], [-0.75], [2.5], [True], commission=0.06)
    assert float(r[0]) == pytest.approx(0.5 * 1.5 * 0.94)


def test_ou_won():
    assert list(ou_won([2, 1, 3], [1, 1, 2], [True, True, False])) == [True, False, False]


# ---------------------------------------------------------------------------
# Grid-derived market probabilities
# ---------------------------------------------------------------------------

def test_grid_matches_v1_grid():
    from clv.baselines import poisson_grid_probs
    grid = score_grids([1.4], [1.1])[0]
    p_h, p_d, p_a = poisson_grid_probs(1.4, 1.1)
    assert np.tril(grid, -1).sum() == pytest.approx(p_h, abs=1e-12)
    assert np.trace(grid) == pytest.approx(p_d, abs=1e-12)


def test_over25_prob_consistency():
    grid = score_grids([1.4], [1.1])[0]
    goals = np.arange(len(grid))
    under = ((goals[:, None] + goals[None, :]) <= 2)
    assert over25_prob([1.4], [1.1])[0] == pytest.approx(1.0 - (grid * under).sum())
    # More expected goals -> higher P(over).
    assert over25_prob([2.5], [2.0])[0] > over25_prob([1.0], [0.8])[0]


def test_ah_probs_sum_and_symmetry():
    mp = margin_probs([1.3, 1.3], [1.3, 1.3])
    assert np.allclose(mp.sum(axis=1), 1.0)
    # Symmetric teams at line 0: win and lose masses equal; push = P(draw).
    p_win, p_push, p_lose = ah_win_push_lose(mp, [0.0, 0.0])
    assert p_win[0] == pytest.approx(p_lose[0])
    grid = score_grids([1.3], [1.3])[0]
    assert p_push[0] == pytest.approx(np.trace(grid))
    # Conditional cover at line 0 for equal teams is exactly 0.5.
    assert ah_cover_prob(mp, [0.0])[0] == pytest.approx(0.5)


def test_ah_quarter_line_is_average_of_halves():
    mp = margin_probs([1.6], [1.1])
    w_q, p_q, l_q = ah_win_push_lose(mp, [-0.25])
    w_0, p_0, l_0 = ah_win_push_lose(mp, [0.0])
    w_h, p_h, l_h = ah_win_push_lose(mp, [-0.5])
    assert w_q[0] == pytest.approx((w_0[0] + w_h[0]) / 2)
    assert p_q[0] == pytest.approx((p_0[0] + p_h[0]) / 2)
    assert l_q[0] == pytest.approx((l_0[0] + l_h[0]) / 2)


def test_ah_hand_computed_two_by_two():
    # Tiny hand-checkable world: only scores 0-0, 1-0, 0-1, 1-1 possible.
    # margins: -1 (0-1), 0 (0-0 and 1-1), +1 (1-0).
    mp = np.zeros((1, 21))
    mp[0, 10 - 1] = 0.2   # margin -1
    mp[0, 10] = 0.5       # margin 0
    mp[0, 10 + 1] = 0.3   # margin +1
    p_win, p_push, p_lose = ah_win_push_lose(mp, [0.0])
    assert (p_win[0], p_push[0], p_lose[0]) == pytest.approx((0.3, 0.5, 0.2))
    # Home -0.25: half at 0 (win 0.3 push 0.5), half at -0.5 (win 0.3, lose 0.7).
    p_win, p_push, p_lose = ah_win_push_lose(mp, [-0.25])
    assert p_win[0] == pytest.approx(0.3)
    assert p_push[0] == pytest.approx(0.25)
    assert p_lose[0] == pytest.approx(0.45)
    # Conditional cover: 0.3 / 0.75.
    assert ah_cover_prob(mp, [-0.25])[0] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Data-dependent tests
# ---------------------------------------------------------------------------

pytestmark_data = pytest.mark.skipif(
    not DATA_PRESENT, reason="raw data missing -- run `python -m clv.download` first"
)


@pytest.fixture(scope="module")
def df():
    from clv.load import load_matches
    return load_matches()


@pytestmark_data
def test_market_populations(df):
    ou = market_population(df, OU_SPEC)
    ah = market_population(df, AH_SPEC)
    assert abs(len(ou) - 2478) <= 10
    assert abs(len(ah) - 1541) <= 20
    # Both are subsets of the Pinnacle-complete new era.
    assert ou["pinnacle_complete"].all() and ah["pinnacle_complete"].all()
    assert (ah["ah_line"] == ah["ahc_line"]).all()


@pytestmark_data
def test_calibration_frames(df):
    for spec in (OU_SPEC, AH_SPEC):
        cal = market_calibration(market_population(df, spec), spec)
        assert set(cal["selection"]) == set(spec.sides)
        assert cal["close_ev"].notna().all()
        # Two sides per match, no more.
        assert (cal.groupby("match_id").size() == 2).all()


@pytestmark_data
def test_no_lookahead_market_probs(df):
    """Gate MG5: future injection must not change market probabilities;
    the same injection in the PAST must (placebo)."""
    cfg = ModelConfig("mkt", venue=False, alpha=1.0)
    target_date = pd.Timestamp("2023-01-03")
    targets = df[df["date"] == target_date].iloc[[0]]

    def market_probs(frame):
        preds = predict(frame, cfg, targets=targets)
        assert len(preds) == 1
        lam_h, lam_a = preds.iloc[0]["lam_h"], preds.iloc[0]["lam_a"]
        mp = margin_probs([lam_h], [lam_a])
        return (
            float(over25_prob([lam_h], [lam_a])[0]),
            float(ah_cover_prob(mp, [-0.5])[0]),
        )

    def fake(days):
        row = targets.iloc[0].copy()
        row["match_id"] = 999_999
        row["date"] = target_date + pd.Timedelta(days=days)
        row["fthg"], row["ftag"], row["ftr"] = 30, 0, "H"
        row["sot_h"], row["sot_a"] = 40.0, 0.0
        row["pinnacle_complete"] = False
        return row.to_frame().T

    base = market_probs(df)
    future = market_probs(pd.concat([df, fake(3)], ignore_index=True))
    assert base == future  # bit-identical
    past = market_probs(pd.concat([df, fake(-3)], ignore_index=True))
    assert base != past  # placebo proves the test can detect leakage


@pytestmark_data
def test_model_probs_merge(df):
    cfg = ModelConfig("mkt", venue=False, alpha=1.0)
    window = df[(df["date"] >= pd.Timestamp("2023-01-01"))
                & (df["date"] <= pd.Timestamp("2023-02-01"))]
    preds = predict(df, cfg, targets=window)
    pop = market_population(df, OU_SPEC)
    merged = market_model_probs(pop, OU_SPEC, preds)
    assert len(merged) > 0
    assert ((merged["p_side0"] > 0) & (merged["p_side0"] < 1)).all()
