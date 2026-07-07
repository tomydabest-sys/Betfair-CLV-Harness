"""Gate G6: injecting a fake FUTURE match must not change any prior prediction.

A fake absurd result (30-0) is appended after a target match's date; the
target's predicted probabilities must be bit-identical with and without the
injection. A placebo (same injection dated BEFORE the target) must change the
prediction -- proving the test can actually detect leakage.
"""

import pandas as pd
import pytest

from clv import DATA_RAW, SEASONS
from clv.baselines import predict_matches
from clv.load import load_matches

pytestmark = pytest.mark.skipif(
    not all((DATA_RAW / f"E0_{s}.csv").exists() for s in SEASONS),
    reason="raw data missing -- run `python -m clv.download` first",
)


@pytest.fixture(scope="module")
def df():
    return load_matches()


def _fake_match(target: pd.Series, date: pd.Timestamp) -> pd.DataFrame:
    fake = target.copy()
    fake["match_id"] = 999_999
    fake["date"] = date
    fake["fthg"], fake["ftag"], fake["ftr"] = 30, 0, "H"
    fake["pinnacle_complete"] = False
    return fake.to_frame().T


def _predict_target(df: pd.DataFrame, target: pd.Series) -> tuple:
    preds = predict_matches(df, targets=target.to_frame().T)
    assert len(preds) == 1, "target match must be eligible for prediction"
    row = preds.iloc[0]
    return (row["p_h"], row["p_d"], row["p_a"])


def test_future_injection_does_not_change_prediction(df):
    # A mid-dataset target with plenty of history on both sides.
    target = df[df["date"] == pd.Timestamp("2018-01-01")].iloc[0]
    baseline = _predict_target(df, target)

    injected = pd.concat(
        [df, _fake_match(target, target["date"] + pd.Timedelta(days=3))],
        ignore_index=True,
    )
    with_future = _predict_target(injected, target)

    # Bit-identical, not approximately equal.
    assert baseline == with_future


def test_same_day_match_is_excluded_from_training(df):
    # Training uses strictly-earlier dates, so a same-day anomaly is invisible.
    target = df[df["date"] == pd.Timestamp("2018-01-01")].iloc[0]
    baseline = _predict_target(df, target)

    injected = pd.concat(
        [df, _fake_match(target, target["date"])], ignore_index=True
    )
    assert baseline == _predict_target(injected, target)


def test_past_injection_changes_prediction(df):
    # Placebo control: the same anomaly dated BEFORE the target must move the
    # prediction, otherwise the two tests above prove nothing.
    target = df[df["date"] == pd.Timestamp("2018-01-01")].iloc[0]
    baseline = _predict_target(df, target)

    injected = pd.concat(
        [df, _fake_match(target, target["date"] - pd.Timedelta(days=3))],
        ignore_index=True,
    )
    assert baseline != _predict_target(injected, target)
