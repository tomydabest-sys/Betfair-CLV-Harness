"""Gate G1/G2 material: row counts, date bounds, schema normalization, tripwires."""

import pandas as pd
import pytest

from clv import DATA_RAW, SEASONS
from clv.load import BFE_COLS, MAX_COLS, PS_COLS, PSC_COLS, load_matches

pytestmark = pytest.mark.skipif(
    not all((DATA_RAW / f"E0_{s}.csv").exists() for s in SEASONS),
    reason="raw data missing -- run `python -m clv.download` first",
)


@pytest.fixture(scope="module")
def df():
    return load_matches()


def test_row_counts(df):
    assert len(df) == 5320
    assert (df.groupby("season").size() == 380).all()


def test_date_bounds_and_order(df):
    assert df["date"].min() >= pd.Timestamp("2012-07-01")
    assert df["date"].max() <= pd.Timestamp("2026-06-30")
    assert df["date"].is_monotonic_increasing


def test_schema_normalized(df):
    # BbMx*/BbAv* must have been folded into max_*/avg_* for every season.
    for col in MAX_COLS + ["avg_h", "avg_d", "avg_a"]:
        assert df[col].notna().all(), f"{col} has nulls after normalization"


def test_team_tripwire(df):
    teams = set(df["home"]) | set(df["away"])
    assert len(teams) <= 40
    # Names are consistent across seasons; spot-check known spellings.
    assert "Man United" in teams
    assert "Nott'm Forest" in teams


def test_pinnacle_complete_flag(df):
    n = int(df["pinnacle_complete"].sum())
    assert abs(n - 5150) <= 10
    incomplete = df[~df["pinnacle_complete"]]
    assert (incomplete["season"] == "2526").all()
    assert (incomplete["date"] >= pd.Timestamp("2026-01-01")).all()
    # Complete rows really are complete.
    complete = df[df["pinnacle_complete"]]
    assert complete[PS_COLS + PSC_COLS].notna().all().all()


def test_bfe_only_recent_seasons(df):
    early = df[~df["season"].isin(["2425", "2526"])]
    assert early[BFE_COLS].isna().all().all()
    assert df.loc[df["season"] == "2425", BFE_COLS].notna().all().all()


def test_results_columns(df):
    assert df["ftr"].isin(["H", "D", "A"]).all()
    assert (df["fthg"] >= 0).all() and (df["ftag"] >= 0).all()
    # FTR must agree with the goal counts.
    derived = pd.Series("D", index=df.index).where(df["fthg"] == df["ftag"], other=None)
    derived = derived.mask(df["fthg"] > df["ftag"], "H").mask(df["fthg"] < df["ftag"], "A")
    assert (derived == df["ftr"]).all()
