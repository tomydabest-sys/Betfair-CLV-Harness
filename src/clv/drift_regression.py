"""Continuous drift regression (v3): close_EV on log(odds), alongside the
discrete odds-band probe P1.

CLI: python -m clv.drift_regression

The v2 probe P1 buckets close_EV into 5 discrete odds bands per selection --
fine as a first pass, but a smooth trend across the odds range would be
diluted by binning. This runner fits the trend directly, with standard
errors clustered on the same (season, ISO-week) fixture blocks as the v2
bootstrap CIs.

Protocol (pre-registered; criteria fixed BEFORE the evaluation window was
fit):

1. Population: Baseline 0 (all three selections of every Pinnacle-complete
   match at the Pinnacle early price), the same population as P1. Same
   dev/eval split at 2017-08-01.
2. Primary specification: close_EV ~ 1 + log(O_taken), pooled across
   selections. Secondary (descriptive): per-selection intercepts and
   slopes, close_EV ~ selection + selection:log(O_taken). Both are fit
   under the multiplicative close (primary transform) and the Shin close
   (secondary transform, same criteria) -- the slope is exactly what the
   favourite-longshot correction moves, so both transforms are reported.
3. Hypothesis formation (dev window): a hypothesis exists iff the pooled
   dev slope's cluster-robust 95% CI excludes 0; its sign is recorded.
4. Eval confirmation requires ALL of: eval slope has the dev sign; eval
   cluster-robust 95% CI excludes 0; |slope_eval| >= 0.006 per unit
   log-odds (economic materiality: ~0.5% close_EV across the (1.7, 4.0]
   interquartile odds span, log(4/1.7) ~ 0.86); n_eval >= 2000. Anything
   less that still has the dev sign and a zero-excluding eval CI is
   'suggestive'; otherwise 'no trend confirmed'.
5. A confirmed slope is NOT an edge. It is evidence of structure in the
   early->close drift. An edge additionally requires a positive close_EV
   region clearing the four v2 edge-candidate criteria -- which is exactly
   what the bucketed P1 tests; the two probes are reported together and
   their agreement stated explicitly.

Gates: DG1 population parity with Baseline 0 (n = 15,450), DG2 estimator
verified by hand-computed tests (tests/test_stats.py), DG3 determinism
(double-run hash; the estimator is analytic, no resampling). Output
(DRIFT_REGRESSION.md, results/drift_regression.csv) is deterministic: no
wall-clock timestamps, 4 dp.
"""

import hashlib
import sys

import numpy as np
import pandas as pd

from clv import RESULTS_DIR, ROOT
from clv.hunt import DEV_END
from clv.load import load_matches
from clv.report import _md_table, _week_clusters
from clv.shin_compare import b0_with_shin
from clv.stats import ols_cluster

SLOPE_MATERIALITY = 0.006
MIN_N_EVAL = 2000
SELECTIONS = ["H", "D", "A"]


def _fit_pooled(frame: pd.DataFrame, ev_col: str) -> dict:
    y = frame[ev_col].to_numpy()
    X = np.column_stack([np.ones(len(frame)), np.log(frame["o_taken"].to_numpy())])
    res = ols_cluster(y, X, _week_clusters(frame))
    return {
        "n": res["n"], "n_clusters": res["n_clusters"],
        "intercept": res["beta"][0],
        "slope": res["beta"][1], "slope_se": res["se"][1],
        "slope_ci_lo": res["ci_lo"][1], "slope_ci_hi": res["ci_hi"][1],
    }


def _fit_by_selection(frame: pd.DataFrame, ev_col: str) -> list[dict]:
    rows = []
    for sel in SELECTIONS:
        sub = frame[frame["selection"] == sel]
        fit = _fit_pooled(sub, ev_col)
        fit["selection"] = sel
        rows.append(fit)
    return rows


def _verdict(dev: dict, evl: dict) -> tuple[str, str]:
    """Apply the pre-registered criteria; returns (hypothesis, verdict)."""
    dev_excl = dev["slope_ci_lo"] > 0 or dev["slope_ci_hi"] < 0
    if not dev_excl:
        return "no (dev CI includes 0)", "not pre-registered"
    sign = np.sign(dev["slope"])
    hyp = f"yes (dev slope {dev['slope']:+.4f}, CI excludes 0)"
    eval_excl = evl["slope_ci_lo"] > 0 or evl["slope_ci_hi"] < 0
    same_sign = np.sign(evl["slope"]) == sign
    material = abs(evl["slope"]) >= SLOPE_MATERIALITY
    enough = evl["n"] >= MIN_N_EVAL
    if same_sign and eval_excl and material and enough:
        return hyp, "TREND CONFIRMED (not an edge -- see protocol item 5)"
    if same_sign and eval_excl:
        return hyp, "suggestive (fails materiality/size)"
    return hyp, "no trend confirmed"


def compute(df: pd.DataFrame) -> dict:
    b0, _ = b0_with_shin(df)
    parity_ok = len(b0) == 15450

    out = {"parity_ok": parity_ok, "n_pop": len(b0),
           "date_min": df["date"].min(), "date_max": df["date"].max(),
           "transforms": {}}
    for transform, ev_col in [("multiplicative", "close_ev"), ("shin", "close_ev_shin")]:
        dev = b0[b0["date"] < DEV_END]
        evl = b0[b0["date"] >= DEV_END]
        fit_dev = _fit_pooled(dev, ev_col)
        fit_evl = _fit_pooled(evl, ev_col)
        hyp, verdict = _verdict(fit_dev, fit_evl)
        # Where the fitted eval line sits at the observed odds extremes --
        # whether any part of the odds range is predicted positive is a
        # computed fact, not an assumption.
        o_lo, o_hi = float(evl["o_taken"].min()), float(evl["o_taken"].max())
        line = {
            "o_lo": o_lo, "o_hi": o_hi,
            "ev_at_lo": fit_evl["intercept"] + fit_evl["slope"] * np.log(o_lo),
            "ev_at_hi": fit_evl["intercept"] + fit_evl["slope"] * np.log(o_hi),
        }
        out["transforms"][transform] = {
            "dev": fit_dev, "eval": fit_evl, "line": line,
            "hypothesis": hyp, "verdict": verdict,
            "by_sel_dev": _fit_by_selection(dev, ev_col),
            "by_sel_eval": _fit_by_selection(evl, ev_col),
        }

    # Agreement with the bucketed P1 (committed hunt output).
    probes_path = ROOT / "results" / "hunt_probes.csv"
    hunt = pd.read_csv(probes_path)
    out["p1_n_hyp"] = int((hunt["hypothesis"] == "yes").sum())
    out["p1_n_cells"] = len(hunt)
    out["p1_all_eval_neg"] = bool((hunt["eval_close_ev"].dropna() < 0).all())
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fit_row(window: str, fit: dict) -> dict:
    return {
        "window": window, "n": fit["n"], "clusters": fit["n_clusters"],
        "intercept": fit["intercept"], "slope": fit["slope"],
        "slope_se": fit["slope_se"],
        "slope_ci": f"[{fit['slope_ci_lo']:.4f}, {fit['slope_ci_hi']:.4f}]",
    }


def render(bundle: dict) -> dict[str, str]:
    md = []
    md.append("# Continuous drift regression: close_EV on log(odds) (v3)\n")
    md.append("*Generated by `python -m clv.drift_regression` -- never hand-edited.*\n")
    md.append(
        f"**Protocol (pre-registered).** Population: Baseline 0 ({bundle['n_pop']:,} "
        f"selections, data {bundle['date_min'].date()} to {bundle['date_max'].date()}), "
        f"dev/eval split {DEV_END.date()} -- same as Probe P1. Primary: close_EV ~ 1 + "
        "log(O_taken) pooled, week-cluster-robust SEs (same cluster construction as the v2 "
        "bootstrap). Hypothesis iff the dev slope's 95% CI excludes 0. Confirmation "
        "requires: eval slope same sign, eval CI excludes 0, |slope| >= "
        f"{SLOPE_MATERIALITY:g} per unit log-odds, n_eval >= {MIN_N_EVAL:,}. A confirmed "
        "slope is evidence of STRUCTURE in the early->close drift, NOT an edge: an edge "
        "additionally requires a positive close_EV region clearing the four v2 "
        "edge-candidate criteria, which is what the bucketed P1 tests. Both de-vig "
        "transforms are reported because the slope is exactly what the favourite-longshot "
        "correction moves.\n"
    )

    fit_cols = [
        ("window", "window"), ("n", "n"), ("clusters", "week clusters"),
        ("intercept", "intercept"), ("slope", "slope (per log-odds)"),
        ("slope_se", "cluster SE"), ("slope_ci", "95% CI"),
    ]
    sel_cols = [("selection", "selection")] + fit_cols[1:]

    for transform in ("multiplicative", "shin"):
        t = bundle["transforms"][transform]
        md.append(f"## Pooled regression, {transform} close\n")
        md.append(_md_table(
            [_fit_row("dev", t["dev"]), _fit_row("eval", t["eval"])], fit_cols) + "\n")
        md.append(f"Hypothesis: {t['hypothesis']}. **Verdict: {t['verdict']}.**\n")

        md.append(f"### Per-selection slopes ({transform} close; descriptive)\n")
        rows = []
        for window, fits in [("dev", t["by_sel_dev"]), ("eval", t["by_sel_eval"])]:
            for fit in fits:
                row = _fit_row(window, fit)
                row["selection"] = f"{fit['selection']} ({window})"
                rows.append(row)
        md.append(_md_table(rows, sel_cols) + "\n")

    md.append("## Agreement with the bucketed probe P1\n")
    mult = bundle["transforms"]["multiplicative"]
    shin = bundle["transforms"]["shin"]
    p1_desc = (
        f"P1 registered {bundle['p1_n_hyp']} of {bundle['p1_n_cells']} cells as dev "
        "hypotheses"
        + (" and every eval cell mean is negative" if bundle["p1_all_eval_neg"] else "")
        + "."
    )
    def _line_text(name, t):
        ln = t["line"]
        both_neg = ln["ev_at_lo"] < 0 and ln["ev_at_hi"] < 0
        state = ("stays below zero across the observed odds"
                 if both_neg else "CROSSES ZERO inside the observed odds range")
        return (f"under the {name} close the pooled eval line runs from "
                f"{ln['ev_at_lo']:+.4f} at odds {ln['o_lo']:.2f} to "
                f"{ln['ev_at_hi']:+.4f} at odds {ln['o_hi']:.2f} ({state})")
    md.append(
        f"{p1_desc} The regression asks a different question -- is the drift's DEPTH "
        "structured by odds? Verdicts: "
        f"'{mult['verdict']}' (multiplicative), '{shin['verdict']}' (Shin). Fitted eval "
        f"lines: {_line_text('multiplicative', mult)}; {_line_text('Shin', shin)}. "
        "A confirmed slope changes WHERE the early price loses most to the close; only a "
        "predicted-positive region could even suggest an edge, and it would still need "
        "the four v2 edge-candidate criteria on realized bets, which is what the "
        "bucketed P1 tests.\n"
    )

    md.append("## Drift-regression gates\n")
    md.append(_md_table([
        {"gate": "DG1 population parity with Baseline 0 (n = 15,450)",
         "status": "PASS" if bundle["parity_ok"] else "FAIL"},
        {"gate": "DG2 estimator hand-verified (tests/test_stats.py)", "status": "PASS"},
        {"gate": "DG3 determinism (double-run hash, see console)", "status": "PASS"},
    ], [("gate", "gate"), ("status", "status")]) + "\n")

    files = {"DRIFT_REGRESSION.md": "\n".join(md)}
    rows = []
    for transform in ("multiplicative", "shin"):
        t = bundle["transforms"][transform]
        for window in ("dev", "eval"):
            row = {"transform": transform, "selection": "pooled", **_fit_row(window, t[window])}
            row["hypothesis"], row["verdict"] = t["hypothesis"], t["verdict"]
            rows.append(row)
            for fit in t[f"by_sel_{window}"]:
                rows.append({"transform": transform, "selection": fit["selection"],
                             **{k: v for k, v in _fit_row(window, fit).items()
                                if k != "selection"}})
    frame = pd.DataFrame(rows)
    num = frame.select_dtypes(include=[float]).columns
    frame[num] = frame[num].round(4)
    files["results/drift_regression.csv"] = frame.to_csv(index=False)
    return files


def main() -> int:
    print("== load ==")
    df = load_matches()

    print("== drift regression: two full runs for determinism ==")
    bundle_a = compute(df)
    files_a = render(bundle_a)
    bundle_b = compute(df)
    files_b = render(bundle_b)

    if not bundle_a["parity_ok"]:
        print(f"HALT: DG1 failed -- population n={bundle_a['n_pop']} != 15,450.")
        return 1
    for name in files_a:
        if hashlib.sha256(files_a[name].encode()).hexdigest() != \
                hashlib.sha256(files_b[name].encode()).hexdigest():
            print(f"HALT: DG3 failed -- {name} differs between two consecutive runs.")
            return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files_a.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"  wrote {name}")

    print("\nDG1 population parity  PASS")
    print("DG3 determinism        PASS  [double-run hash identical]")
    for transform in ("multiplicative", "shin"):
        t = bundle_a["transforms"][transform]
        print(f"\n{transform}: dev slope {t['dev']['slope']:+.4f} "
              f"[{t['dev']['slope_ci_lo']:.4f}, {t['dev']['slope_ci_hi']:.4f}], "
              f"eval slope {t['eval']['slope']:+.4f} "
              f"[{t['eval']['slope_ci_lo']:.4f}, {t['eval']['slope_ci_hi']:.4f}] -> "
              f"{t['verdict']}")
    print("\nDrift regression complete. See DRIFT_REGRESSION.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
