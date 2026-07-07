"""v2 model-ladder tests: parity with v1, valid probabilities, blend bounds,
and the same no-lookahead discipline as gate G6."""

import numpy as np
import pandas as pd
import pytest

from clv import DATA_RAW, SEASONS
from clv.baselines import predict_matches, _devig_cols
from clv.load import load_matches
from clv.models import ModelConfig, blend_predictions, predict

pytestmark = pytest.mark.skipif(
    not all((DATA_RAW / f"E0_{s}.csv").exists() for s in SEASONS),
    reason="raw data missing -- run `python -m clv.download` first",
)


@pytest.fixture(scope="module")
def df():
    return load_matches()


@pytest.fixture(scope="module")
def targets(df):
    # A small, fixed target set keeps the walk-forward tests fast.
    return df[(df["date"] >= pd.Timestamp("2018-01-01"))
              & (df["date"] <= pd.Timestamp("2018-01-31"))]


def test_engine_reproduces_v1_exactly(df, targets):
    v1 = predict_matches(df, targets=targets)
    m0 = predict(df, ModelConfig("m0", venue=False, alpha=1.0), targets=targets)
    assert len(v1) == len(m0) > 0
    assert np.array_equal(
        v1[["p_h", "p_d", "p_a"]].to_numpy(), m0[["p_h", "p_d", "p_a"]].to_numpy()
    )


@pytest.mark.parametrize("venue,alpha,blend", [
    (True, 1.0, 0.0), (False, 0.7, 0.0), (True, 0.5, 0.0), (False, 1.0, 0.5),
])
def test_probabilities_valid(df, targets, venue, alpha, blend):
    preds = predict(df, ModelConfig("t", venue=venue, alpha=alpha, blend=blend), targets=targets)
    p = preds[["p_h", "p_d", "p_a"]].to_numpy()
    assert len(preds) > 0
    assert np.all(p > 0) and np.all(p < 1)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-9)


def test_blend_bounds(df, targets):
    pure = predict(df, ModelConfig("p", venue=False, alpha=1.0), targets=targets)
    # blend=1.0 must equal the de-vigged Pinnacle early price exactly.
    full = blend_predictions(pure, df, 1.0)
    merged = df.merge(full, on="match_id")
    market = _devig_cols(merged, "ps")
    assert np.allclose(merged[["p_h", "p_d", "p_a"]].to_numpy(), market, atol=1e-12)
    # blend=0.0 must return the pure model unchanged.
    zero = blend_predictions(pure, df, 0.0)
    assert np.array_equal(
        zero[["p_h", "p_d", "p_a"]].to_numpy(), pure[["p_h", "p_d", "p_a"]].to_numpy()
    )


def _fake_future(target: pd.Series, days: int) -> pd.DataFrame:
    fake = target.copy()
    fake["match_id"] = 999_999
    fake["date"] = target["date"] + pd.Timedelta(days=days)
    fake["fthg"], fake["ftag"], fake["ftr"] = 30, 0, "H"
    fake["sot_h"], fake["sot_a"] = 40.0, 0.0
    fake["pinnacle_complete"] = False
    return fake.to_frame().T


@pytest.mark.parametrize("config", [
    ModelConfig("venue", venue=True, alpha=1.0),
    ModelConfig("shots", venue=False, alpha=0.7),
    ModelConfig("blend", venue=False, alpha=0.7, blend=0.5),
])
def test_no_lookahead(df, config):
    target = df[df["date"] == pd.Timestamp("2018-01-01")].iloc[[0]]
    base = predict(df, config, targets=target)
    injected = pd.concat([df, _fake_future(target.iloc[0], 3)], ignore_index=True)
    after = predict(injected, config, targets=target)
    assert len(base) == len(after) == 1
    for col in ["p_h", "p_d", "p_a"]:
        assert base.iloc[0][col] == after.iloc[0][col]
    # Placebo: the same anomaly in the PAST must change the prediction.
    past = pd.concat([df, _fake_future(target.iloc[0], -3)], ignore_index=True)
    changed = predict(past, config, targets=target)
    assert any(base.iloc[0][c] != changed.iloc[0][c] for c in ["p_h", "p_d", "p_a"])
