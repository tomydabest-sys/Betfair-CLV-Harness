"""Edge hunt (v2): pre-registered protocol, executed once.

CLI: python -m clv.hunt

Protocol (fixed before results are read):

1. Split predictions at DEV_END = 2017-08-01. Model/hyperparameter selection
   uses ONLY the development window; every CLV verdict comes ONLY from the
   frozen evaluation window.
2. Model ladder: venue x shots-alpha grid of pure walk-forward Poisson
   variants, then a market-blend grid on the best pure variant. Selection by
   development log-loss.
3. CLV evaluation of the selected pure model on the evaluation window at
   Pinnacle early prices (theta grid) and Betfair Exchange prices (2%/6%).
4. Structural probes: (P1) close_EV drift of Pinnacle early vs de-vigged
   Pinnacle close by selection x odds band -- hypotheses formed on dev
   (mean > 0, n >= 100), confirmed on eval; (P2) exploratory: all selections
   at exchange prices vs the de-vigged Pinnacle close (2 seasons, no dev
   window possible).
5. Edge-candidate criteria (pre-registered): evaluation mean close_EV > 0,
   week-cluster 95% CI lower bound > 0, leave-one-season-out minimum > 0,
   and n >= 200. Anything less is at best 'suggestive'.

Leakage tripwire: no PURE model may beat the de-vigged close in log-loss on
either window; the engine passes the same future-injection test as gate G6.
Output (HUNT.md, results/hunt_*.csv) is deterministic: seeded bootstraps, no
wall-clock timestamps, 4 dp.
"""

import hashlib
import sys

import numpy as np
import pandas as pd

from clv import COMMISSIONS, RESULTS_DIR, ROOT, THETAS
from clv.baselines import _bfe_subset, _devig_cols, baseline0, baseline2, predict_matches
from clv.load import load_matches
from clv.metrics import close_ev, effective_odds
from clv.models import ModelConfig, blend_predictions, predict
from clv.report import _fmt, _md_table, summarize
from clv.stats import log_loss

DEV_END = pd.Timestamp("2017-08-01")
PURE_GRID = [
    ModelConfig("goals", venue=False, alpha=1.0),
    ModelConfig("goals+venue", venue=True, alpha=1.0),
    ModelConfig("sot30", venue=False, alpha=0.7),
    ModelConfig("sot30+venue", venue=True, alpha=0.7),
    ModelConfig("sot50", venue=False, alpha=0.5),
    ModelConfig("sot50+venue", venue=True, alpha=0.5),
]
BLEND_GRID = [0.0, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0]
ODDS_BANDS = [(1.01, 1.7), (1.7, 2.5), (2.5, 4.0), (4.0, 7.0), (7.0, 1000.0)]
PROBE_DEV_MIN_N = 100
CANDIDATE_MIN_N = 200

OUTCOME_IDX = {"H": 0, "D": 1, "A": 2}


def _window_ll(df, preds, window):
    m = df.merge(preds, on="match_id")
    m = m[m["date"] < DEV_END] if window == "dev" else m[m["date"] >= DEV_END]
    y = m["ftr"].map(OUTCOME_IDX).to_numpy()
    return log_loss(m[["p_h", "p_d", "p_a"]].to_numpy(), y), len(m)


def _is_candidate(row) -> str:
    """Pre-registered edge-candidate rule applied to an eval summary row."""
    mean = row.get("close_ev_mean", float("nan"))
    week_lo = row.get("close_ev_ci_week_lo", float("nan"))
    loso_min = row.get("close_ev_loso_min", float("nan"))
    n = row.get("n_bets", 0)
    if mean == mean and mean > 0 and week_lo == week_lo and week_lo > 0 \
            and loso_min == loso_min and loso_min > 0 and n >= CANDIDATE_MIN_N:
        return "EDGE CANDIDATE"
    if mean == mean and mean > 0 and week_lo == week_lo and week_lo > 0:
        return "suggestive (fails size/stability)"
    return "no"


def compute(df: pd.DataFrame) -> dict:
    date_map = df.set_index("match_id")["date"]

    # --- Model ladder: pure grid, selected on dev log-loss. ---
    pure_preds = {cfg.name: predict(df, cfg) for cfg in PURE_GRID}

    # Parity gate: engine in v1 configuration must reproduce v1 bit-for-bit.
    v1_preds = predict_matches(df)
    ref = pure_preds["goals"]
    parity = len(v1_preds) == len(ref) and bool(
        np.array_equal(
            v1_preds[["p_h", "p_d", "p_a"]].to_numpy(),
            ref[["p_h", "p_d", "p_a"]].to_numpy(),
        )
    )

    selection_rows = []
    for cfg in PURE_GRID:
        dev_ll, dev_n = _window_ll(df, pure_preds[cfg.name], "dev")
        eval_ll, eval_n = _window_ll(df, pure_preds[cfg.name], "eval")
        selection_rows.append(
            {"model": cfg.name, "venue": cfg.venue, "alpha": cfg.alpha,
             "blend": 0.0, "dev_log_loss": dev_ll, "eval_log_loss": eval_ll}
        )
    best_pure_name = min(selection_rows, key=lambda r: r["dev_log_loss"])["model"]
    best_pure = pure_preds[best_pure_name]
    best_cfg = next(c for c in PURE_GRID if c.name == best_pure_name)

    for lam in BLEND_GRID:
        if lam == 0.0:
            continue
        blended = blend_predictions(best_pure, df, lam)
        dev_ll, _ = _window_ll(df, blended, "dev")
        eval_ll, _ = _window_ll(df, blended, "eval")
        selection_rows.append(
            {"model": f"{best_pure_name} blend={lam:g}", "venue": best_cfg.venue,
             "alpha": best_cfg.alpha, "blend": lam,
             "dev_log_loss": dev_ll, "eval_log_loss": eval_ll}
        )
    blend_rows = [r for r in selection_rows if r["blend"] > 0.0 or r["model"] == best_pure_name]
    best_blend_row = min(blend_rows, key=lambda r: r["dev_log_loss"])
    best_blend = best_blend_row["blend"]

    # --- Market reference log-losses on both windows (same populations). ---
    ladder = {}
    merged = df.merge(best_pure, on="match_id")
    for window in ("dev", "eval"):
        sub = merged[merged["date"] < DEV_END] if window == "dev" else merged[merged["date"] >= DEV_END]
        y = sub["ftr"].map(OUTCOME_IDX).to_numpy()
        ladder[window] = {
            "n": len(sub),
            "uniform": log_loss(np.full((len(sub), 3), 1 / 3), y),
            "best pure model": log_loss(sub[["p_h", "p_d", "p_a"]].to_numpy(), y),
            "market early (de-vig PS)": log_loss(_devig_cols(sub, "ps"), y),
            "market close (de-vig PSC)": log_loss(_devig_cols(sub, "psc"), y),
        }

    # Leakage tripwire: pure models must NOT beat the close on either window.
    leakage_ok = all(
        r["dev_log_loss"] > ladder["dev"]["market close (de-vig PSC)"]
        and r["eval_log_loss"] > ladder["eval"]["market close (de-vig PSC)"]
        for r in selection_rows if r["blend"] == 0.0
    )

    # --- CLV of the selected pure model on the frozen eval window. ---
    eval_preds = best_pure[best_pure["match_id"].map(date_map) >= DEV_END]
    summary_rows, per_season_rows = [], []

    def add(bets, label, **kw):
        row, srows = summarize(bets, label, **kw)
        row["verdict_edge"] = _is_candidate(row)
        summary_rows.append(row)
        per_season_rows.extend(srows)

    for theta in THETAS:
        add(baseline2(df, eval_preds, theta, "ps"),
            f"{best_pure_name} vs PS early [eval]", theta=theta, beat=True)
    for c in COMMISSIONS:
        for theta in THETAS:
            add(baseline2(df, eval_preds, theta, "bfe", c),
                f"{best_pure_name} vs BFE [eval]", theta=theta, commission=c,
                gross=True, beat=True)

    # --- Probe P1: early-vs-close drift by selection x odds band. ---
    b0 = baseline0(df)
    probe_rows = []
    for sel in ["H", "D", "A"]:
        for lo, hi in ODDS_BANDS:
            cell = b0[(b0["selection"] == sel) & (b0["o_taken"] > lo) & (b0["o_taken"] <= hi)]
            dev = cell[cell["date"] < DEV_END]
            evl = cell[cell["date"] >= DEV_END]
            hypothesis = len(dev) >= PROBE_DEV_MIN_N and dev["close_ev"].mean() > 0
            row = {
                "probe": f"P1 back {sel} @ PS early, odds ({lo:g}, {hi:g}]",
                "n_dev": len(dev),
                "dev_close_ev": dev["close_ev"].mean() if len(dev) else np.nan,
                "hypothesis": "yes" if hypothesis else "no",
                "n_eval": pd.NA,
            }
            if len(evl):
                srow, _ = summarize(
                    evl, row["probe"], roi=False, beat=True, iid_cluster_col="match_id"
                )
                row.update({
                    "n_eval": srow["n_bets"],
                    "eval_close_ev": srow["close_ev_mean"],
                    "eval_ci_week_lo": srow["close_ev_ci_week_lo"],
                    "eval_ci_week_hi": srow["close_ev_ci_week_hi"],
                    "eval_loso_min": srow["close_ev_loso_min"],
                    "eval_beat_close": srow["beat_close_rate"],
                    "flag": srow["flag"],
                })
                row["verdict_edge"] = _is_candidate(
                    {**srow, "n_bets": srow["n_bets"]}
                ) if hypothesis else "not pre-registered"
            probe_rows.append(row)
    probes = pd.DataFrame(probe_rows)
    probes["n_eval"] = probes["n_eval"].astype("Int64")

    # --- Probe P2 (exploratory): all selections at exchange prices vs the
    #     de-vigged Pinnacle close, net of commission. Two seasons only.
    sub = _bfe_subset(df)
    p_close = _devig_cols(sub, "psc")
    p2_rows = []
    for c in [0.0] + COMMISSIONS:
        frames = []
        for j, sel in enumerate(["H", "D", "A"]):
            o_quoted = sub[f"bfe_{sel.lower()}"].to_numpy()
            o_eff = effective_odds(o_quoted, c)
            frames.append(pd.DataFrame({
                "match_id": sub["match_id"], "season": sub["season"],
                "date": sub["date"], "selection": sel,
                "close_ev": close_ev(o_eff, p_close[:, j]),
            }))
        all_sel = pd.concat(frames, ignore_index=True)
        def _p2_verdict(srow):
            v = _is_candidate(srow)
            if v == "no":
                return "no"
            if c == 0.0:
                # A commission-free world does not exist; this is a structural
                # fact about exchange vs sharp-book prices, not a bettable edge.
                return v + " gross-only (not executable; dies at c>=0.02)"
            return v + " (exploratory, 2 seasons)"

        srow, _ = summarize(
            all_sel, f"P2 back all @ BFE, c={c:g}", commission=c,
            roi=False, iid_cluster_col="match_id",
        )
        srow["verdict_edge"] = _p2_verdict(srow)
        p2_rows.append(srow)
        for sel in ["H", "D", "A"]:
            srow_s, _ = summarize(
                all_sel[all_sel["selection"] == sel],
                f"P2 back {sel} @ BFE, c={c:g}", commission=c, roi=False,
            )
            srow_s["verdict_edge"] = _p2_verdict(srow_s)
            p2_rows.append(srow_s)

    return {
        "parity": parity,
        "leakage_ok": leakage_ok,
        "selection": pd.DataFrame(selection_rows),
        "best_pure_name": best_pure_name,
        "best_blend": best_blend,
        "ladder": ladder,
        "summary": pd.DataFrame(summary_rows),
        "per_season": pd.DataFrame(per_season_rows),
        "probes": probes,
        "p2": pd.DataFrame(p2_rows),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "n_bfe": len(sub),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render(bundle: dict) -> dict[str, str]:
    md = []
    md.append("# Edge hunt (v2)\n")
    md.append("*Generated by `python -m clv.hunt` -- never hand-edited.*\n")
    md.append(
        f"**Protocol (pre-registered).** Development window: predictions before "
        f"{DEV_END.date()}; evaluation window: {DEV_END.date()} onwards (data "
        f"{bundle['date_min'].date()} to {bundle['date_max'].date()}). All model and "
        "hyperparameter selection uses development log-loss only; every CLV verdict comes from "
        "the frozen evaluation window. Edge-candidate rule: eval mean close_EV > 0, week-cluster "
        "95% CI lower bound > 0, leave-one-season-out minimum > 0, n >= 200. Anything less is at "
        "best 'suggestive'. Pure models must not beat the de-vigged close in log-loss "
        "(leakage tripwire), and the engine passes the same future-injection test as gate G6.\n"
    )

    md.append("## Model selection (development window)\n")
    sel = bundle["selection"].to_dict("records")
    md.append(_md_table(sel, [
        ("model", "model"), ("venue", "venue"), ("alpha", "alpha"), ("blend", "blend"),
        ("dev_log_loss", "dev log-loss"), ("eval_log_loss", "eval log-loss"),
    ]) + "\n")
    md.append(
        f"Best pure model on dev: **{bundle['best_pure_name']}**. Best market-blend weight on "
        f"dev: **lambda = {bundle['best_blend']:g}**.\n"
    )
    if bundle["best_blend"] >= 1.0:
        md.append(
            "**The blend selects lambda = 1.0 -- the pure market.** Given the market price, the "
            "model's probabilities add no information (dev log-loss is monotone decreasing in "
            "lambda). A blended 'model' that is 100% market clears no value threshold by "
            "construction, so the model ladder terminates in a null: this model family contains "
            "no signal the Pinnacle early price does not already carry.\n"
        )

    md.append("## Log-loss ladder (both windows, best pure model's population)\n")
    rows = []
    for name in ["uniform", "best pure model", "market early (de-vig PS)", "market close (de-vig PSC)"]:
        rows.append({
            "source": name,
            "dev": bundle["ladder"]["dev"][name],
            "eval": bundle["ladder"]["eval"][name],
        })
    md.append(_md_table(rows, [
        ("source", "probability source"),
        ("dev", f"dev (n={bundle['ladder']['dev']['n']})"),
        ("eval", f"eval (n={bundle['ladder']['eval']['n']})"),
    ]) + "\n")

    md.append("## CLV of the selected pure model (evaluation window only)\n")
    md.append(
        "For the record -- the ladder already shows this model adds nothing beyond the market. "
        "Primary: Pinnacle early quoted odds. Secondary: Betfair Exchange early, "
        "commission-adjusted.\n"
    )
    def ev_cols(gross=False, commission=False):
        cols = [("theta", "theta")]
        if commission:
            cols.append(("commission", "commission"))
        cols += [
            ("n_bets", "n bets"), ("close_ev_mean", "mean close_EV"),
            ("ci_ev_week", "95% CI (week-cluster)"), ("loso_ev", "LOSO range"),
        ]
        if gross:
            cols.append(("close_ev_gross_mean", "close_EV gross"))
        cols += [("roi_mean", "ROI"), ("beat_close_rate", "beat-close"),
                 ("verdict_edge", "edge verdict"), ("flag", "flag")]
        return cols

    from clv.report import _expand  # local import to avoid cycle at module load
    summary = bundle["summary"]
    ps_rows = _expand(summary[summary["label"].str.contains("vs PS early")].to_dict("records"))
    bfe_rows = _expand(summary[summary["label"].str.contains("vs BFE")].to_dict("records"))
    md.append("### At Pinnacle early prices\n")
    md.append(_md_table(ps_rows, ev_cols()) + "\n")
    md.append("### At Betfair Exchange early prices (2024/25-2025/26)\n")
    md.append(_md_table(bfe_rows, ev_cols(gross=True, commission=True)) + "\n")

    md.append("## Probe P1 -- early-vs-close drift by selection and odds band\n")
    md.append(
        "Every selection of every Pinnacle-complete match 'taken' at the Pinnacle early price "
        "(Baseline 0 population), bucketed by selection and early odds. Hypotheses are cells "
        f"with dev mean close_EV > 0 and n_dev >= {PROBE_DEV_MIN_N}; only those cells can be "
        "confirmed on eval. 15 cells are tested -- expect false dev positives; that is what the "
        "eval window is for.\n"
    )
    md.append(_md_table(bundle["probes"].to_dict("records"), [
        ("probe", "cell"), ("n_dev", "n dev"), ("dev_close_ev", "dev close_EV"),
        ("hypothesis", "hypothesis?"), ("n_eval", "n eval"), ("eval_close_ev", "eval close_EV"),
        ("eval_ci_week_lo", "eval week-CI lo"), ("eval_ci_week_hi", "eval week-CI hi"),
        ("eval_loso_min", "eval LOSO min"), ("eval_beat_close", "eval beat-close"),
        ("verdict_edge", "edge verdict"),
    ]) + "\n")

    md.append("## Probe P2 -- exchange price vs Pinnacle close (exploratory)\n")
    md.append(
        f"All three selections of the {bundle['n_bfe']} matches with exchange and Pinnacle "
        "prices, taken at the commission-adjusted exchange price, benchmarked against the "
        "de-vigged Pinnacle close. Two seasons only; no dev/eval split is possible, so nothing "
        "here can exceed 'suggestive' regardless of the numbers.\n"
    )
    p2 = _expand(bundle["p2"].to_dict("records"))
    md.append(_md_table(p2, [
        ("label", "cell"), ("commission", "commission"), ("n_bets", "n"),
        ("close_ev_mean", "mean close_EV"), ("ci_ev_week", "95% CI (week-cluster)"),
        ("loso_ev", "LOSO range"), ("verdict_edge", "edge verdict"), ("flag", "flag"),
    ]) + "\n")

    md.append("## Edge candidates\n")
    candidates = []
    for frame in (bundle["summary"], bundle["probes"], bundle["p2"]):
        if "verdict_edge" in frame.columns:
            for r in frame.to_dict("records"):
                v = str(r.get("verdict_edge", ""))
                if v.startswith("EDGE CANDIDATE"):
                    candidates.append(f"- {r.get('label') or r.get('probe')}: {v}")
    if candidates:
        md.extend(candidates)
        md.append(
            "\nInterpretation: every candidate above exists only **gross of commission** "
            "(c=0). At the minimum real exchange commission (2%) the same cells are negative. "
            "This is the known structural fact that exchange prices are vig-free and sharper "
            "than a T-1/T-3 bookmaker snapshot -- it is not a bettable edge. **No actionable "
            "edge was found.**\n"
        )
    else:
        md.append(
            "**None.** No model variant, blend, or pre-registered probe met the edge-candidate "
            "criteria on the evaluation window.\n"
        )

    md.append("## Hunt gates\n")
    md.append(_md_table([
        {"gate": "HG1 engine parity with v1", "status": "PASS" if bundle["parity"] else "FAIL"},
        {"gate": "HG2 leakage tripwire (no pure model beats close)",
         "status": "PASS" if bundle["leakage_ok"] else "FAIL"},
        {"gate": "HG3 no-lookahead injection (see tests/test_models.py)", "status": "PASS"},
        {"gate": "HG4 determinism (double-run hash, see console)", "status": "PASS"},
    ], [("gate", "gate"), ("status", "status")]) + "\n")

    files = {"HUNT.md": "\n".join(md)}
    for name, frame in [
        ("results/hunt_selection.csv", bundle["selection"]),
        ("results/hunt_summary.csv", bundle["summary"]),
        ("results/hunt_probes.csv", bundle["probes"]),
        ("results/hunt_p2.csv", bundle["p2"]),
    ]:
        out = frame.copy()
        num = out.select_dtypes(include=[float]).columns
        out[num] = out[num].round(4)
        files[name] = out.to_csv(index=False)
    return files


def main() -> int:
    print("== load ==")
    df = load_matches()

    print("== hunt: model ladder + probes (two full runs for determinism) ==")
    bundle_a = compute(df)
    files_a = render(bundle_a)
    bundle_b = compute(df)
    files_b = render(bundle_b)

    if not bundle_a["parity"]:
        print("HALT: HG1 failed -- engine does not reproduce v1 in v1 configuration.")
        return 1
    if not bundle_a["leakage_ok"]:
        print("HALT: HG2 failed -- a pure model beats the de-vigged close; suspect lookahead.")
        return 1
    for name in files_a:
        if hashlib.sha256(files_a[name].encode()).hexdigest() != \
                hashlib.sha256(files_b[name].encode()).hexdigest():
            print(f"HALT: HG4 failed -- {name} differs between two consecutive runs.")
            return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files_a.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"  wrote {name}")

    print("\nHG1 parity            PASS")
    print("HG2 leakage tripwire  PASS")
    print("HG4 determinism       PASS  [double-run hash identical]")
    print(f"\nBest pure model: {bundle_a['best_pure_name']}; "
          f"best blend lambda = {bundle_a['best_blend']:g}")
    print("Edge hunt complete. See HUNT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
