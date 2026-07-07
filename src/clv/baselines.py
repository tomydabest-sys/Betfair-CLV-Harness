"""The three baselines (spec section 6).

Baseline 0  -- instrument calibration: take every selection at Pinnacle early,
               measure drift to the de-vigged Pinnacle close. CLV only, no ROI.
Baseline 1  -- cross-book disagreement: de-vigged Pinnacle early as the model,
               value rule vs market-best (1a) or Betfair Exchange early (1b).
Baseline 2  -- toy walk-forward Poisson goals model, value rule vs Pinnacle
               early (primary) or Betfair Exchange early (secondary).

Every function returns a per-bet DataFrame with one row per taken selection:
match_id, season, date, selection, o_taken, close_ev (and _gross variants /
returns where applicable). Aggregation and CIs live in stats.py/report.py.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson

from clv.devig import devig
from clv.metrics import beat_close, close_ev, effective_odds, flat_return

SELECTIONS = ["H", "D", "A"]

BURN_IN_END = pd.Timestamp("2013-08-01")  # season 2012/13 is pure burn-in
MIN_PRIOR_MATCHES = 19
SHRINKAGE_K = 10.0
HALF_LIFE_DAYS = 390.0
LAMBDA_CLIP = (0.2, 6.0)
GOAL_GRID = 11  # goals 0..10 each side


def _devig_cols(df, prefix):
    cols = [f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]
    p_h, p_d, p_a, _ = devig(df[cols[0]].to_numpy(), df[cols[1]].to_numpy(), df[cols[2]].to_numpy())
    return np.column_stack([p_h, p_d, p_a])


# ---------------------------------------------------------------------------
# Baseline 0
# ---------------------------------------------------------------------------

def baseline0(df: pd.DataFrame) -> pd.DataFrame:
    """All three selections of every Pinnacle-complete match at PS* early.

    CLV-only calibration of the instrument; ROI is deliberately not computed
    (backing all three outcomes of every match is not a strategy).
    """
    pc = df[df["pinnacle_complete"]]
    p_close = _devig_cols(pc, "psc")

    rows = []
    for j, sel in enumerate(SELECTIONS):
        suffix = sel.lower()
        o_taken = pc[f"ps_{suffix}"].to_numpy()
        o_close = pc[f"psc_{suffix}"].to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "match_id": pc["match_id"].to_numpy(),
                    "season": pc["season"].to_numpy(),
                    "date": pc["date"].to_numpy(),
                    "selection": sel,
                    "o_taken": o_taken,
                    "close_ev": close_ev(o_taken, p_close[:, j]),
                    "beat_close": beat_close(o_taken, o_close),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).sort_values(
        ["match_id", "selection"], kind="stable"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Value rule (spec section 5.6) -- shared by baselines 1 and 2
# ---------------------------------------------------------------------------

def value_rule_bets(
    matches: pd.DataFrame,
    p_model: np.ndarray,
    o_avail: np.ndarray,
    theta: float,
) -> pd.DataFrame:
    """Take at most one selection per match: iff p_model * O_avail >= 1 + theta.

    If several selections in a match clear the threshold, only the one with
    the highest p_model * O_avail is taken (H/D/A are mutually exclusive
    outcomes; treating them as independent bets would double-count).

    Returns the taken subset of ``matches`` with columns ``selection`` (H/D/A),
    ``sel_idx`` (0/1/2) and ``o_taken`` appended.
    """
    value = p_model * o_avail  # (n, 3)
    best_idx = np.nanargmax(value, axis=1)
    best_value = value[np.arange(len(value)), best_idx]
    take = best_value >= 1.0 + theta

    taken = matches.loc[take].copy()
    taken["sel_idx"] = best_idx[take]
    taken["selection"] = np.array(SELECTIONS)[best_idx[take]]
    taken["o_taken"] = o_avail[take, best_idx[take]]
    return taken


def _attach_outcomes(taken: pd.DataFrame) -> pd.DataFrame:
    taken["won"] = taken["selection"] == taken["ftr"]
    return taken


# ---------------------------------------------------------------------------
# Baseline 1a -- de-vigged Pinnacle early vs market-best bookmaker price
# ---------------------------------------------------------------------------

def baseline1a(df: pd.DataFrame, theta: float) -> pd.DataFrame:
    pc = df[df["pinnacle_complete"]].reset_index(drop=True)
    p_model = _devig_cols(pc, "ps")
    o_avail = pc[["max_h", "max_d", "max_a"]].to_numpy()

    taken = _attach_outcomes(value_rule_bets(pc, p_model, o_avail, theta))
    p_close = _devig_cols(taken, "psc")
    sel = taken["sel_idx"].to_numpy()
    o_taken = taken["o_taken"].to_numpy()

    taken["close_ev"] = close_ev(o_taken, p_close[np.arange(len(taken)), sel])
    taken["ret"] = flat_return(o_taken, taken["won"].to_numpy())  # bookmaker: gross
    return taken.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Baseline 1b -- de-vigged Pinnacle early vs Betfair Exchange early
# ---------------------------------------------------------------------------

def _bfe_subset(df: pd.DataFrame) -> pd.DataFrame:
    bfe_ok = df[["bfe_h", "bfe_d", "bfe_a"]].notna().all(axis=1)
    return df[df["pinnacle_complete"] & bfe_ok].reset_index(drop=True)


def baseline1b(df: pd.DataFrame, theta: float, commission: float) -> pd.DataFrame:
    """2425-2526 subset; exchange odds commission-adjusted per spec section 5.4.

    Selection and net figures use O_eff at the given commission; gross (c=0)
    close_EV/ROI on the same taken bets are reported for transparency.
    """
    sub = _bfe_subset(df)
    p_model = _devig_cols(sub, "ps")
    o_quoted = sub[["bfe_h", "bfe_d", "bfe_a"]].to_numpy()
    o_eff = effective_odds(o_quoted, commission)

    taken = _attach_outcomes(value_rule_bets(sub, p_model, o_eff, theta))
    idx = np.arange(len(taken))
    sel = taken["sel_idx"].to_numpy()
    p_close = _devig_cols(taken, "psc")[idx, sel]
    quoted_taken = taken[["bfe_h", "bfe_d", "bfe_a"]].to_numpy()[idx, sel]

    taken["o_quoted"] = quoted_taken
    taken["close_ev"] = close_ev(taken["o_taken"].to_numpy(), p_close)
    taken["close_ev_gross"] = close_ev(quoted_taken, p_close)
    won = taken["won"].to_numpy()
    taken["ret"] = flat_return(quoted_taken, won, commission=commission)
    taken["ret_gross"] = flat_return(quoted_taken, won, commission=0.0)
    return taken.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Baseline 2 -- toy walk-forward Poisson model
# ---------------------------------------------------------------------------

def poisson_grid_probs(lam_h: float, lam_a: float) -> tuple[float, float, float]:
    """Independent Poisson 11x11 scoreline grid, renormalized to sum to 1."""
    goals = np.arange(GOAL_GRID)
    grid = np.outer(poisson.pmf(goals, lam_h), poisson.pmf(goals, lam_a))
    grid = grid / grid.sum()
    p_h = float(np.tril(grid, -1).sum())  # home goals > away goals
    p_d = float(np.trace(grid))
    p_a = float(np.triu(grid, 1).sum())
    return p_h, p_d, p_a


def shrunk_rate(weights: np.ndarray, values: np.ndarray, g_bar: float, k: float = SHRINKAGE_K) -> float:
    """Weighted rate shrunk toward the league mean: (sum(w*v) + k*g_bar) / (sum(w) + k)."""
    return (float(np.sum(weights * values)) + k * g_bar) / (float(np.sum(weights)) + k)


def predict_matches(df: pd.DataFrame, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Walk-forward Poisson predictions for eligible matches.

    Training data for a match at date t is every match in ``df`` dated
    STRICTLY earlier than t (all seasons pooled). Eligibility: date >=
    2013-08-01, both teams have >= 19 prior matches, and Pinnacle-complete.
    ``targets`` (default: all of ``df``) restricts which matches to predict;
    the training pool is always the full ``df``.
    """
    hist = df.sort_values("date", kind="stable").reset_index(drop=True)
    dates = hist["date"].to_numpy()
    days = dates.astype("datetime64[D]").astype(np.int64)
    home = hist["home"].to_numpy()
    away = hist["away"].to_numpy()
    fthg = hist["fthg"].to_numpy(dtype=float)
    ftag = hist["ftag"].to_numpy(dtype=float)

    if targets is None:
        targets = df
    targets = targets.sort_values("date", kind="stable")

    records = []
    for date_t, group in targets.groupby("date", sort=True):
        if date_t < BURN_IN_END:
            continue
        # Strictly-earlier training window (no lookahead; enforced by gate G6).
        k = int(np.searchsorted(dates, np.datetime64(date_t), side="left"))
        if k == 0:
            continue
        day_t = np.datetime64(date_t, "D").astype(np.int64)
        w = 0.5 ** ((day_t - days[:k]) / HALF_LIFE_DAYS)
        sum_w = float(w.sum())
        mu_h = float(np.sum(w * fthg[:k])) / sum_w
        mu_a = float(np.sum(w * ftag[:k])) / sum_w
        g_bar = (mu_h + mu_a) / 2.0

        h_slice, a_slice = home[:k], away[:k]

        for row in group.itertuples(index=False):
            if not row.pinnacle_complete:
                continue
            strengths = {}
            eligible = True
            for team in (row.home, row.away):
                at_home = h_slice == team
                at_away = a_slice == team
                n_prior = int(at_home.sum() + at_away.sum())
                if n_prior < MIN_PRIOR_MATCHES:
                    eligible = False
                    break
                mask = at_home | at_away
                w_team = w[mask]
                scored = np.where(at_home[mask], fthg[:k][mask], ftag[:k][mask])
                conceded = np.where(at_home[mask], ftag[:k][mask], fthg[:k][mask])
                strengths[team] = (
                    shrunk_rate(w_team, scored, g_bar) / g_bar,     # attack
                    shrunk_rate(w_team, conceded, g_bar) / g_bar,   # defence (>1 = leaky)
                )
            if not eligible:
                continue

            attack_h, _ = strengths[row.home]
            attack_a, _ = strengths[row.away]
            defence_h = strengths[row.home][1]
            defence_a = strengths[row.away][1]
            lam_h = float(np.clip(mu_h * attack_h * defence_a, *LAMBDA_CLIP))
            lam_a = float(np.clip(mu_a * attack_a * defence_h, *LAMBDA_CLIP))
            p_h, p_d, p_a = poisson_grid_probs(lam_h, lam_a)
            records.append(
                (row.match_id, lam_h, lam_a, p_h, p_d, p_a)
            )

    preds = pd.DataFrame(
        records, columns=["match_id", "lam_h", "lam_a", "p_h", "p_d", "p_a"]
    )
    return preds


def baseline2(
    df: pd.DataFrame,
    preds: pd.DataFrame,
    theta: float,
    price_source: str = "ps",
    commission: float = 0.0,
) -> pd.DataFrame:
    """Value-rule bets from the toy model's probabilities.

    price_source 'ps': Pinnacle early quoted odds, gross (primary run);
    beat-close vs PSC* is valid (same source). price_source 'bfe': exchange
    odds commission-adjusted (secondary run, 2425-2526 subset).
    """
    merged = df.merge(preds, on="match_id", how="inner")
    if price_source == "bfe":
        merged = merged[merged[["bfe_h", "bfe_d", "bfe_a"]].notna().all(axis=1)]
    merged = merged.reset_index(drop=True)

    p_model = merged[["p_h", "p_d", "p_a"]].to_numpy()
    cols = [f"{price_source}_h", f"{price_source}_d", f"{price_source}_a"]
    o_quoted = merged[cols].to_numpy()
    o_avail = effective_odds(o_quoted, commission) if commission else o_quoted

    taken = _attach_outcomes(value_rule_bets(merged, p_model, o_avail, theta))
    idx = np.arange(len(taken))
    sel = taken["sel_idx"].to_numpy()
    p_close = _devig_cols(taken, "psc")[idx, sel]
    quoted_taken = taken[cols].to_numpy()[idx, sel]
    won = taken["won"].to_numpy()

    taken["o_quoted"] = quoted_taken
    taken["close_ev"] = close_ev(taken["o_taken"].to_numpy(), p_close)
    taken["ret"] = flat_return(quoted_taken, won, commission=commission)
    if price_source == "ps":
        # Same-source comparison: taken PS* vs closing PSC* quoted odds.
        o_close = taken[["psc_h", "psc_d", "psc_a"]].to_numpy()[idx, sel]
        taken["beat_close"] = beat_close(quoted_taken, o_close)
    else:
        taken["close_ev_gross"] = close_ev(quoted_taken, p_close)
        taken["ret_gross"] = flat_return(quoted_taken, won, commission=0.0)
        # Same-source comparison also valid: BFE early vs BFEC close.
        bfec = taken[["bfec_h", "bfec_d", "bfec_a"]].to_numpy()[idx, sel]
        taken["beat_close"] = np.where(
            np.isnan(bfec), np.nan, beat_close(quoted_taken, bfec)
        )
    return taken.reset_index(drop=True)
