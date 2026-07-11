"""Markets extension (v3): primitives for Pinnacle Over/Under 2.5 goals and
Asian handicap CLV measurement.

Scope. Pinnacle O/U and AH columns (early AND closing) exist only in the
Max/Avg-era files (1920 onwards); the BbMx era carries BetBrain aggregates
with no closing prices, so CLV is unmeasurable there and the old era is out
of scope. The EPL-1X2 verdicts are NOT reused: each market runs the full
protocol fresh on its own population (see clv.markets_hunt).

Asian handicap treatment (worked out, not assumed):

- The AH pair (PAHH, PAHA) at line ``AHh`` is a 2-way market with pushes.
  The multiplicative 2-way de-vig ``devig2`` recovers the probability of
  covering CONDITIONAL on the bet being decided: a fair price O satisfies
  p_win*(O-1) = p_lose, i.e. 1/O = p_win/(p_win+p_lose), and this identity
  holds for quarter lines too when p_win/p_lose are the stake-weighted
  mixtures over the two adjacent half lines. ``close_EV = p*_close x
  O_taken - 1`` is therefore the expected profit per unit CONDITIONAL on a
  decided bet; the unconditional EV is (1 - p_push) times it -- same sign,
  slightly smaller magnitude.
- The line moves between early and close in ~38% of matches. A closing
  price on a different line is a DIFFERENT BET, so every AH early-vs-close
  comparison here is restricted to the ``ah_line_unchanged`` population
  (1,541 of 2,490 AH-complete matches); the exclusion is counted and
  reported, never silent.
- Realised ROI settles the actual bet: win/push/lose per half line, with
  quarter-line stakes split half-and-half across the adjacent lines.

Model probabilities for both markets come from the SAME walk-forward
Poisson engine as v1/v2 (clv.models.predict), via the identical renormalized
11x11 scoreline grid -- no new estimation, no lookahead surface beyond what
gate G6 / HG3 already test.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

from clv.baselines import GOAL_GRID
from clv.devig import devig2
from clv.metrics import beat_close, close_ev, effective_odds

MARKET_DEV_END = pd.Timestamp("2022-08-01")

# Margins representable on the 11x11 goal grid.
MARGINS = np.arange(-(GOAL_GRID - 1), GOAL_GRID)


@dataclass(frozen=True)
class MarketSpec:
    key: str            # "ou" | "ah"
    name: str
    sides: tuple        # labels for the two sides
    early: tuple        # tidy early-odds columns (side order)
    close: tuple        # tidy closing-odds columns
    bfe: tuple          # exchange early columns
    bfec: tuple         # exchange closing columns


OU_SPEC = MarketSpec(
    "ou", "Over/Under 2.5 goals", ("O", "U"),
    ("pou_o", "pou_u"), ("pouc_o", "pouc_u"),
    ("bfe_ou_o", "bfe_ou_u"), ("bfec_ou_o", "bfec_ou_u"),
)
AH_SPEC = MarketSpec(
    "ah", "Asian handicap", ("H", "A"),
    ("pah_h", "pah_a"), ("pahc_h", "pahc_a"),
    ("bfe_ah_h", "bfe_ah_a"), ("bfec_ah_h", "bfec_ah_a"),
)


def market_population(df: pd.DataFrame, spec: MarketSpec) -> pd.DataFrame:
    """The CLV population for a market.

    O/U: every O/U-complete match (the 2.5 line is the same bet early and at
    the close by construction). AH: AH-complete matches whose line is
    UNCHANGED early->close -- a moved line is a different bet.
    """
    mask = df["ou_complete"] if spec.key == "ou" else df["ah_line_unchanged"]
    return df[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Market probabilities from the walk-forward Poisson rates
# ---------------------------------------------------------------------------

def score_grids(lam_h, lam_a) -> np.ndarray:
    """Renormalized independent-Poisson scoreline grids, (n, 11, 11).

    Row-for-row identical to baselines.poisson_grid_probs' grid.
    """
    lam_h = np.asarray(lam_h, dtype=float)
    lam_a = np.asarray(lam_a, dtype=float)
    goals = np.arange(GOAL_GRID)
    ph = poisson.pmf(goals[None, :], lam_h[:, None])
    pa = poisson.pmf(goals[None, :], lam_a[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    return grid / grid.sum(axis=(1, 2), keepdims=True)


def over25_prob(lam_h, lam_a) -> np.ndarray:
    """P(total goals >= 3) from the renormalized grid."""
    grid = score_grids(lam_h, lam_a)
    goals = np.arange(GOAL_GRID)
    over = (goals[:, None] + goals[None, :]) >= 3
    return (grid * over[None, :, :]).sum(axis=(1, 2))


def margin_probs(lam_h, lam_a) -> np.ndarray:
    """P(home goals - away goals = d) for d in MARGINS, shape (n, 21)."""
    grid = score_grids(lam_h, lam_a)
    goals = np.arange(GOAL_GRID)
    diff = goals[:, None] - goals[None, :]
    out = np.zeros((len(grid), len(MARGINS)))
    for i, d in enumerate(MARGINS):
        out[:, i] = grid[:, diff == d].sum(axis=1)
    return out


def _line_components(lines: np.ndarray) -> tuple:
    """Split quarter lines into their two adjacent half/integer lines.

    Returns (l1, l2): equal for integer/half lines; +/-0.25 apart for
    quarter lines (each half carrying half the stake).
    """
    lines = np.asarray(lines, dtype=float)
    quarter = (lines * 2) % 1 != 0
    l1 = np.where(quarter, lines - 0.25, lines)
    l2 = np.where(quarter, lines + 0.25, lines)
    return l1, l2


def ah_win_push_lose(mprobs: np.ndarray, lines) -> tuple:
    """Stake-weighted (win, push, lose) masses for the HOME side at ``lines``.

    A home bet at single line l wins iff margin + l > 0, pushes iff
    margin + l == 0 (integer lines only). Quarter lines mix the two adjacent
    lines half-and-half.
    """
    l1, l2 = _line_components(lines)
    p_win = np.zeros(len(mprobs))
    p_push = np.zeros(len(mprobs))
    for comp in (l1, l2):
        win_mask = MARGINS[None, :] > -comp[:, None]
        push_mask = MARGINS[None, :] == -comp[:, None]
        p_win += 0.5 * (mprobs * win_mask).sum(axis=1)
        p_push += 0.5 * (mprobs * push_mask).sum(axis=1)
    return p_win, p_push, 1.0 - p_win - p_push


def ah_cover_prob(mprobs: np.ndarray, lines) -> np.ndarray:
    """Model probability the HOME side covers, conditional on a decided bet.

    This is the quantity 2-way de-vig recovers from quoted AH prices, so the
    model and the market live in the same probability space. The away side's
    conditional probability is its complement (same conditioning event).
    """
    p_win, _, p_lose = ah_win_push_lose(mprobs, lines)
    return p_win / (p_win + p_lose)


# ---------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------

def ou_won(fthg, ftag, side_is_over) -> np.ndarray:
    """O/U 2.5 outcome; the half-goal line means every bet is decided."""
    total = np.asarray(fthg, dtype=float) + np.asarray(ftag, dtype=float)
    over = total >= 3
    return np.where(np.asarray(side_is_over, dtype=bool), over, ~over)


def ah_flat_return(margin, lines, odds, home_side, commission=0.0) -> np.ndarray:
    """Flat 1-unit-stake return of an AH bet settled at the actual margin.

    ``home_side`` True = backing the home team at home line ``lines``; the
    away bet mirrors (margin and line negated). Quarter-line stakes are split
    half-and-half across the adjacent lines; pushes return the stake (0).
    Commission (exchange only) is deducted from net winnings per spec 5.4.
    """
    margin = np.asarray(margin, dtype=float)
    lines = np.asarray(lines, dtype=float)
    odds = np.asarray(odds, dtype=float)
    home_side = np.asarray(home_side, dtype=bool)

    eff_margin = np.where(home_side, margin, -margin)
    eff_line = np.where(home_side, lines, -lines)
    l1, l2 = _line_components(eff_line)

    total = np.zeros(len(odds))
    win_ret = (odds - 1.0) * (1.0 - commission)
    for comp in (l1, l2):
        adjusted = eff_margin + comp
        total += 0.5 * np.where(adjusted > 0, win_ret, np.where(adjusted == 0, 0.0, -1.0))
    return total


# ---------------------------------------------------------------------------
# Per-bet frames (calibration and value-rule bets)
# ---------------------------------------------------------------------------

def _devig2_cols(frame: pd.DataFrame, cols: tuple) -> np.ndarray:
    p_x, p_y, _ = devig2(frame[cols[0]].to_numpy(), frame[cols[1]].to_numpy())
    return np.column_stack([p_x, p_y])


def _line_type(lines: np.ndarray) -> np.ndarray:
    lines = np.asarray(lines, dtype=float)
    return np.where(lines % 1 == 0, "integer", np.where(lines % 0.5 == 0, "half", "quarter"))


def market_calibration(pop: pd.DataFrame, spec: MarketSpec) -> pd.DataFrame:
    """B0-equivalent: both sides at Pinnacle early vs the de-vigged close.

    CLV-only instrument calibration (backing both sides is not a strategy).
    """
    p_close = _devig2_cols(pop, spec.close)
    rows = []
    for j, side in enumerate(spec.sides):
        o_taken = pop[spec.early[j]].to_numpy()
        o_close = pop[spec.close[j]].to_numpy()
        frame = pd.DataFrame({
            "match_id": pop["match_id"].to_numpy(),
            "season": pop["season"].to_numpy(),
            "date": pop["date"].to_numpy(),
            "selection": side,
            "o_taken": o_taken,
            "close_ev": close_ev(o_taken, p_close[:, j]),
            "beat_close": beat_close(o_taken, o_close),
        })
        if spec.key == "ah":
            frame["line"] = pop["ah_line"].to_numpy()
            frame["line_type"] = _line_type(pop["ah_line"].to_numpy())
        rows.append(frame)
    return pd.concat(rows, ignore_index=True).sort_values(
        ["match_id", "selection"], kind="stable"
    ).reset_index(drop=True)


def market_model_probs(pop: pd.DataFrame, spec: MarketSpec, preds: pd.DataFrame) -> pd.DataFrame:
    """Merge walk-forward rates onto a market population and derive the
    model's 2-way probability for side 0 (Over / AH home, conditional)."""
    merged = pop.merge(preds[["match_id", "lam_h", "lam_a"]], on="match_id", how="inner")
    merged = merged.reset_index(drop=True)
    if spec.key == "ou":
        p0 = over25_prob(merged["lam_h"].to_numpy(), merged["lam_a"].to_numpy())
    else:
        mp = margin_probs(merged["lam_h"].to_numpy(), merged["lam_a"].to_numpy())
        p0 = ah_cover_prob(mp, merged["ah_line"].to_numpy())
    merged["p_side0"] = p0
    return merged


def market_value_bets(
    merged: pd.DataFrame,
    spec: MarketSpec,
    theta: float,
    price_source: str = "pinnacle",
    commission: float = 0.0,
) -> pd.DataFrame:
    """Value rule ``p_model x O_avail >= 1 + theta``, at most one side per match.

    ``merged`` comes from market_model_probs (has p_side0). For AH the
    probabilities are conditional on a decided bet, so the rule threshold is
    in the same conditional-EV units as close_EV.
    """
    if price_source == "pinnacle":
        quote_cols = spec.early
        sub = merged
    else:
        quote_cols = spec.bfe
        ok = merged[list(quote_cols)].notna().all(axis=1)
        q0, q1 = (merged[c].to_numpy() for c in quote_cols)
        booksum = 1.0 / q0 + 1.0 / q1
        sane = ok & (booksum >= 1.0) & (booksum <= 1.15)
        sub = merged[sane].reset_index(drop=True)
    p_model = np.column_stack([sub["p_side0"].to_numpy(), 1.0 - sub["p_side0"].to_numpy()])
    o_quoted = sub[list(quote_cols)].to_numpy()
    o_avail = effective_odds(o_quoted, commission) if commission else o_quoted

    value = p_model * o_avail
    best = np.argmax(value, axis=1)
    idx = np.arange(len(sub))
    take = value[idx, best] >= 1.0 + theta

    taken = sub.loc[take].copy()
    sel = best[take]
    taken["sel_idx"] = sel
    taken["selection"] = np.array(spec.sides)[sel]
    taken["o_taken"] = o_avail[take][np.arange(len(taken)), sel]
    taken["o_quoted"] = o_quoted[take][np.arange(len(taken)), sel]

    n = np.arange(len(taken))
    p_close = _devig2_cols(taken, spec.close)[n, sel]
    taken["close_ev"] = close_ev(taken["o_taken"].to_numpy(), p_close)

    if spec.key == "ou":
        won = ou_won(taken["fthg"], taken["ftag"], sel == 0)
        win_ret = (taken["o_quoted"].to_numpy() - 1.0) * (1.0 - commission)
        taken["ret"] = np.where(won, win_ret, -1.0)
        if price_source != "pinnacle":
            taken["ret_gross"] = np.where(won, taken["o_quoted"].to_numpy() - 1.0, -1.0)
    else:
        margin = taken["fthg"].to_numpy() - taken["ftag"].to_numpy()
        taken["ret"] = ah_flat_return(
            margin, taken["ah_line"].to_numpy(), taken["o_quoted"].to_numpy(),
            sel == 0, commission=commission,
        )
        if price_source != "pinnacle":
            taken["ret_gross"] = ah_flat_return(
                margin, taken["ah_line"].to_numpy(), taken["o_quoted"].to_numpy(),
                sel == 0, commission=0.0,
            )

    if price_source == "pinnacle":
        o_close = taken[list(spec.close)].to_numpy()[n, sel]
        taken["beat_close"] = beat_close(taken["o_quoted"].to_numpy(), o_close)
    else:
        taken["close_ev_gross"] = close_ev(taken["o_quoted"].to_numpy(), p_close)
        bfec = taken[list(spec.bfec)].to_numpy()[n, sel]
        taken["beat_close"] = np.where(
            np.isnan(bfec), np.nan, beat_close(taken["o_quoted"].to_numpy(), bfec)
        )
    return taken.reset_index(drop=True)
