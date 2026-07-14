"""Walk-forward model ladder for the edge hunt (v2).

Extends the v1 toy Poisson along three axes, each individually switchable:

- venue:  attack/defence estimated separately from home and away fixtures,
          normalized by the league's home/away scoring means;
- alpha:  goals proxy `alpha * goals + (1 - alpha) * SoT * league_conversion`
          (shots on target carry predictive signal beyond goals; alpha = 1.0
          reproduces pure goals);
- blend:  final probabilities mixed with the de-vigged Pinnacle EARLY price,
          `p = (1 - blend) * p_poisson + blend * p_market`. The early price is
          known at bet time, so this is legitimate pre-match information --
          the no-lookahead discipline applies to the TRAINING history only.

Same walk-forward rules as v1: training data is every match dated strictly
before the target; eligibility is date >= 2013-08-01, both teams >= 19 prior
matches, Pinnacle-complete. Enforced by the same injection test as gate G6.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from clv.baselines import (
    BURN_IN_END,
    HALF_LIFE_DAYS,
    MIN_PRIOR_MATCHES,
    LAMBDA_CLIP,
    poisson_grid_probs,
    shrunk_rate,
)
from clv.devig import devig


@dataclass(frozen=True)
class ModelConfig:
    name: str
    venue: bool = False
    alpha: float = 1.0   # 1.0 = goals only; < 1.0 mixes in shots-on-target proxy
    blend: float = 0.0   # 0.0 = pure model; > 0 mixes de-vigged Pinnacle early


def predict(df: pd.DataFrame, config: ModelConfig, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Walk-forward predictions for eligible matches under ``config``.

    Returns a DataFrame with match_id, p_h, p_d, p_a (post-blend).
    """
    hist = df.sort_values("date", kind="stable").reset_index(drop=True)
    dates = hist["date"].to_numpy()
    days = dates.astype("datetime64[D]").astype(np.int64)
    home = hist["home"].to_numpy()
    away = hist["away"].to_numpy()
    fthg = hist["fthg"].to_numpy(dtype=float)
    ftag = hist["ftag"].to_numpy(dtype=float)
    sot_home = hist["sot_h"].to_numpy(dtype=float)
    sot_away = hist["sot_a"].to_numpy(dtype=float)

    if targets is None:
        targets = df
    targets = targets.sort_values("date", kind="stable")

    records = []
    for date_t, group in targets.groupby("date", sort=True):
        if date_t < BURN_IN_END:
            continue
        k = int(np.searchsorted(dates, np.datetime64(date_t), side="left"))
        if k == 0:
            continue
        day_t = np.datetime64(date_t, "D").astype(np.int64)
        w = 0.5 ** ((day_t - days[:k]) / HALF_LIFE_DAYS)
        sum_w = float(w.sum())
        mu_h = float(np.sum(w * fthg[:k])) / sum_w
        mu_a = float(np.sum(w * ftag[:k])) / sum_w
        g_bar = (mu_h + mu_a) / 2.0

        # Per-side goal proxies over the training slice. League scale stays in
        # actual goals; the proxy only redistributes strength between teams.
        if config.alpha < 1.0:
            sot_total = float(np.sum(w * (sot_home[:k] + sot_away[:k])))
            if sot_total > 0:
                conv = float(np.sum(w * (fthg[:k] + ftag[:k]))) / sot_total
                gh = config.alpha * fthg[:k] + (1.0 - config.alpha) * sot_home[:k] * conv
                ga = config.alpha * ftag[:k] + (1.0 - config.alpha) * sot_away[:k] * conv
            else:
                gh, ga = fthg[:k], ftag[:k]
        else:
            gh, ga = fthg[:k], ftag[:k]

        h_slice, a_slice = home[:k], away[:k]

        for row in group.itertuples(index=False):
            if not row.pinnacle_complete:
                continue
            masks = {}
            eligible = True
            for team in (row.home, row.away):
                at_home = h_slice == team
                at_away = a_slice == team
                if int(at_home.sum() + at_away.sum()) < MIN_PRIOR_MATCHES:
                    eligible = False
                    break
                masks[team] = (at_home, at_away)
            if not eligible:
                continue

            home_h, home_a = masks[row.home]  # home team's home / away fixtures
            away_h, away_a = masks[row.away]

            if config.venue:
                # Rates normalized by what the average side scores/concedes at
                # that venue; shrunk toward the relevant league mean.
                att_home = shrunk_rate(w[home_h], gh[home_h], mu_h) / mu_h
                def_home = shrunk_rate(w[home_h], ga[home_h], mu_a) / mu_a
                att_away = shrunk_rate(w[away_a], ga[away_a], mu_a) / mu_a
                def_away = shrunk_rate(w[away_a], gh[away_a], mu_h) / mu_h
                lam_h = mu_h * att_home * def_away
                lam_a = mu_a * att_away * def_home
            else:
                # v1 structure: venue-agnostic factors around g_bar.
                strengths = {}
                for team, (at_home, at_away) in masks.items():
                    mask = at_home | at_away
                    w_team = w[mask]
                    scored = np.where(at_home[mask], gh[mask], ga[mask])
                    conceded = np.where(at_home[mask], ga[mask], gh[mask])
                    strengths[team] = (
                        shrunk_rate(w_team, scored, g_bar) / g_bar,
                        shrunk_rate(w_team, conceded, g_bar) / g_bar,
                    )
                lam_h = mu_h * strengths[row.home][0] * strengths[row.away][1]
                lam_a = mu_a * strengths[row.away][0] * strengths[row.home][1]

            lam_h = float(np.clip(lam_h, *LAMBDA_CLIP))
            lam_a = float(np.clip(lam_a, *LAMBDA_CLIP))
            p_h, p_d, p_a = poisson_grid_probs(lam_h, lam_a)

            if config.blend > 0.0:
                m_h, m_d, m_a, _ = devig(row.ps_h, row.ps_d, row.ps_a)
                lam = config.blend
                p_h = (1 - lam) * p_h + lam * float(m_h)
                p_d = (1 - lam) * p_d + lam * float(m_d)
                p_a = (1 - lam) * p_a + lam * float(m_a)

            records.append((row.match_id, p_h, p_d, p_a, lam_h, lam_a))

    # lam_h/lam_a are the PRE-blend Poisson rates; the markets extension (v3)
    # derives O/U and AH probabilities from them via the same 11x11 grid.
    return pd.DataFrame(
        records, columns=["match_id", "p_h", "p_d", "p_a", "lam_h", "lam_a"]
    )


def blend_predictions(preds: pd.DataFrame, df: pd.DataFrame, blend: float) -> pd.DataFrame:
    """Mix existing pure-model predictions with the de-vigged Pinnacle early
    price without re-running the engine (blending is post-hoc by construction).
    """
    merged = preds.merge(df[["match_id", "ps_h", "ps_d", "ps_a"]], on="match_id", how="left")
    m_h, m_d, m_a, _ = devig(
        merged["ps_h"].to_numpy(), merged["ps_d"].to_numpy(), merged["ps_a"].to_numpy()
    )
    out = preds.copy()
    out["p_h"] = (1 - blend) * merged["p_h"].to_numpy() + blend * m_h
    out["p_d"] = (1 - blend) * merged["p_d"].to_numpy() + blend * m_d
    out["p_a"] = (1 - blend) * merged["p_a"].to_numpy() + blend * m_a
    return out
