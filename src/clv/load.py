"""Load the raw season CSVs into one tidy DataFrame.

Handles the UTF-8 BOM, mixed date formats, and the schema split between the
BbMx*/BbAv* era (1213-1819) and the Max*/Avg* era (1920-2526), normalizing
both generations to max_*/avg_*. Applies the structural assertions from the
spec; any violation raises AssertionError (HALT) rather than being papered
over.
"""

import pandas as pd

from clv import SEASONS
from clv.download import season_path

DATE_MIN = pd.Timestamp("2012-07-01")
DATE_MAX = pd.Timestamp("2026-06-30")

# tidy name -> (new-era column, old-era column); None = same in both.
_ODDS_MAP = {
    "ps_h": ("PSH", None),
    "ps_d": ("PSD", None),
    "ps_a": ("PSA", None),
    "psc_h": ("PSCH", None),
    "psc_d": ("PSCD", None),
    "psc_a": ("PSCA", None),
    "max_h": ("MaxH", "BbMxH"),
    "max_d": ("MaxD", "BbMxD"),
    "max_a": ("MaxA", "BbMxA"),
    "avg_h": ("AvgH", "BbAvH"),
    "avg_d": ("AvgD", "BbAvD"),
    "avg_a": ("AvgA", "BbAvA"),
}

_BFE_MAP = {
    "bfe_h": "BFEH",
    "bfe_d": "BFED",
    "bfe_a": "BFEA",
    "bfec_h": "BFECH",
    "bfec_d": "BFECD",
    "bfec_a": "BFECA",
}

# Markets extension (v3): Pinnacle Over/Under 2.5 and Asian handicap columns.
# These exist ONLY in the Max/Avg-era files (1920 onwards); the BbMx-era files
# carry BetBrain aggregates with no closing prices at all, so CLV is
# unmeasurable there and the old era is deliberately out of scope. Columns
# absent in a season load as NaN (like the BFE 1X2 columns); presence per era
# is asserted in _assert_market_columns / verified in clv.verify.
_MKT_MAP = {
    "pou_o": "P>2.5",       # Pinnacle Over 2.5, early
    "pou_u": "P<2.5",       # Pinnacle Under 2.5, early
    "pouc_o": "PC>2.5",     # Pinnacle Over 2.5, closing
    "pouc_u": "PC<2.5",     # Pinnacle Under 2.5, closing
    "ah_line": "AHh",       # Asian handicap line (home team), early
    "ahc_line": "AHCh",     # Asian handicap line (home team), closing
    "pah_h": "PAHH",        # Pinnacle AH home, early
    "pah_a": "PAHA",        # Pinnacle AH away, early
    "pahc_h": "PCAHH",      # Pinnacle AH home, closing
    "pahc_a": "PCAHA",      # Pinnacle AH away, closing
    "bfe_ou_o": "BFE>2.5",  # Betfair Exchange O/U + AH (2425+ only)
    "bfe_ou_u": "BFE<2.5",
    "bfec_ou_o": "BFEC>2.5",
    "bfec_ou_u": "BFEC<2.5",
    "bfe_ah_h": "BFEAHH",
    "bfe_ah_a": "BFEAHA",
    "bfec_ah_h": "BFECAHH",
    "bfec_ah_a": "BFECAHA",
}

MARKET_ERA_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
POU_COLS = ["pou_o", "pou_u", "pouc_o", "pouc_u"]
PAH_COLS = ["ah_line", "ahc_line", "pah_h", "pah_a", "pahc_h", "pahc_a"]

PS_COLS = ["ps_h", "ps_d", "ps_a"]
PSC_COLS = ["psc_h", "psc_d", "psc_a"]
MAX_COLS = ["max_h", "max_d", "max_a"]
BFE_COLS = ["bfe_h", "bfe_d", "bfe_a"]
BFEC_COLS = ["bfec_h", "bfec_d", "bfec_a"]


def _load_season(season: str) -> pd.DataFrame:
    raw = pd.read_csv(season_path(season), encoding="utf-8-sig")
    raw = raw.dropna(how="all")  # guard against blank trailing lines

    out = pd.DataFrame()
    out["season"] = pd.Series([season] * len(raw), index=raw.index)
    out["date"] = pd.to_datetime(raw["Date"], dayfirst=True, format="mixed")
    out["home"] = raw["HomeTeam"]
    out["away"] = raw["AwayTeam"]
    out["fthg"] = raw["FTHG"].astype(int)
    out["ftag"] = raw["FTAG"].astype(int)
    out["ftr"] = raw["FTR"]
    # Shots on target (v2 edge hunt): verified 0 nulls in all 14 seasons.
    out["sot_h"] = raw["HST"].astype(float)
    out["sot_a"] = raw["AST"].astype(float)

    for tidy, (new_col, old_col) in _ODDS_MAP.items():
        if new_col in raw.columns:
            out[tidy] = raw[new_col].astype(float)
        elif old_col is not None and old_col in raw.columns:
            out[tidy] = raw[old_col].astype(float)
        else:
            raise AssertionError(
                f"season {season}: neither {new_col} nor {old_col} present -- schema drift, HALT"
            )

    for tidy, col in _BFE_MAP.items():
        # Betfair EXCHANGE columns (BFE*), 2425+ only. Never confuse with
        # BFH/BFD/BFA, which are the Betfair Sportsbook -- a different product.
        out[tidy] = raw[col].astype(float) if col in raw.columns else float("nan")

    for tidy, col in _MKT_MAP.items():
        out[tidy] = raw[col].astype(float) if col in raw.columns else float("nan")

    return out


def load_matches() -> pd.DataFrame:
    """Read all 14 seasons; return one tidy row per match with assertions applied."""
    df = pd.concat([_load_season(s) for s in SEASONS], ignore_index=True)
    df = df.sort_values(["date", "home"], kind="stable").reset_index(drop=True)
    df.index.name = "match_id"
    df = df.reset_index()

    df["pinnacle_complete"] = df[PS_COLS + PSC_COLS].notna().all(axis=1)

    # --- Structural assertions (gate G1/G2 raw material). ---
    counts = df.groupby("season", observed=True).size()
    assert (counts == 380).all(), f"row counts per season != 380: {counts.to_dict()}"
    assert len(df) == 5320, f"total rows {len(df)} != 5320"

    assert (df["date"] >= DATE_MIN).all() and (df["date"] <= DATE_MAX).all(), (
        f"dates outside [{DATE_MIN.date()}, {DATE_MAX.date()}]: "
        f"min={df['date'].min()}, max={df['date'].max()}"
    )

    teams = set(df["home"]) | set(df["away"])
    assert len(teams) <= 40, f"team-name tripwire: {len(teams)} distinct names > 40"

    for col in MAX_COLS + ["avg_h", "avg_d", "avg_a"]:
        n = int(df[col].isna().sum())
        assert n == 0, f"{col} has {n} nulls after normalization -- schema drift, HALT"

    assert df["ftr"].isin(["H", "D", "A"]).all(), "unexpected FTR values"
    assert df[["sot_h", "sot_a"]].notna().all().all(), "HST/AST nulls -- schema drift, HALT"

    # Pinnacle incompleteness must be confined to 2526 from 2026-01-01 onwards.
    incomplete = df[~df["pinnacle_complete"]]
    assert (incomplete["season"] == "2526").all(), (
        "Pinnacle nulls outside season 2526 -- HALT"
    )
    assert (incomplete["date"] >= pd.Timestamp("2026-01-01")).all(), (
        "2526 Pinnacle nulls dated before 2026-01-01 -- HALT"
    )

    n_complete = int(df["pinnacle_complete"].sum())
    assert abs(n_complete - 5150) <= 10, (
        f"pinnacle_complete count {n_complete} outside 5150 +/- 10 -- HALT"
    )

    _assert_market_columns(df)

    return df


def _assert_market_columns(df: pd.DataFrame) -> None:
    """Markets-extension (v3) structural assertions; violation HALTs.

    Facts pinned (as of the 2026-07 snapshot): Pinnacle O/U 2.5 and AH columns
    exist for the 7 Max/Avg-era seasons only; O/U has 12 sporadic null rows
    outside the 2526 Pinnacle tail; AH nulls coincide exactly with the tail;
    handicap lines are quarter-multiples; the line is unchanged early->close
    for 1,541 of 2,490 AH-complete matches.
    """
    era = df["season"].isin(MARKET_ERA_SEASONS)

    df["ou_complete"] = df[POU_COLS].notna().all(axis=1)
    df["ah_complete"] = df[PAH_COLS].notna().all(axis=1)
    df["ah_line_unchanged"] = df["ah_complete"] & (df["ah_line"] == df["ahc_line"])

    for col in [c for c in _MKT_MAP if not c.startswith("bfe")]:
        n_old = int(df.loc[~era, col].notna().sum())
        assert n_old == 0, f"{col} present before 1920 ({n_old} rows) -- schema drift, HALT"

    # Market completeness is a subset of Pinnacle 1X2 completeness.
    assert not (df["ou_complete"] & ~df["pinnacle_complete"]).any(), (
        "O/U-complete rows outside the Pinnacle-complete population -- HALT"
    )
    assert not (df["ah_complete"] & ~df["pinnacle_complete"]).any(), (
        "AH-complete rows outside the Pinnacle-complete population -- HALT"
    )

    n_ou = int(df["ou_complete"].sum())
    assert abs(n_ou - 2478) <= 10, f"ou_complete count {n_ou} outside 2478 +/- 10 -- HALT"
    n_ah = int(df["ah_complete"].sum())
    assert abs(n_ah - 2490) <= 10, f"ah_complete count {n_ah} outside 2490 +/- 10 -- HALT"

    # O/U nulls outside the 2526 Pinnacle tail are sporadic and few (12 known).
    sporadic = era & ~df["ou_complete"] & df["pinnacle_complete"]
    assert int(sporadic.sum()) <= 25, (
        f"{int(sporadic.sum())} sporadic O/U-null rows (expected ~12) -- schema drift, HALT"
    )
    # AH nulls coincide exactly with the Pinnacle tail (no sporadic AH gaps).
    assert not (era & ~df["ah_complete"] & df["pinnacle_complete"]).any(), (
        "AH nulls outside the 2526 Pinnacle tail -- HALT"
    )

    # Handicap lines: quarter-multiples in a sane range, both eras of the line.
    for col in ["ah_line", "ahc_line"]:
        lines = df.loc[df[col].notna(), col]
        assert ((lines * 4) % 1 == 0).all(), f"{col} has non-quarter-multiple values -- HALT"
        assert lines.abs().max() <= 5.0, f"{col} outside [-5, +5] -- HALT"

    n_same = int(df["ah_line_unchanged"].sum())
    assert abs(n_same - 1541) <= 20, (
        f"AH line-unchanged count {n_same} outside 1541 +/- 20 -- HALT"
    )
