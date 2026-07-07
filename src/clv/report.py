"""Compute every baseline, aggregate with the section-7 statistics, and render
results/*.csv and RESULTS.md as strings.

Rendered output contains NO wall-clock timestamps -- results are dated by the
dataset's own date range -- and every stochastic step is seeded, so two
consecutive full runs are byte-identical (gate G7). All reported numbers are
rounded to 4 decimal places.
"""

import math

import numpy as np
import pandas as pd

from clv import COMMISSIONS, THETAS
from clv.baselines import (
    _devig_cols,
    baseline0,
    baseline1a,
    baseline1b,
    baseline2,
    predict_matches,
)
from clv.stats import (
    MIN_N_FOR_CI,
    bootstrap_mean_ci,
    log_loss,
    loso_jackknife,
    required_n,
)

OUTCOME_IDX = {"H": 0, "D": 1, "A": 2}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _week_clusters(bets: pd.DataFrame) -> np.ndarray:
    iso = bets["date"].dt.isocalendar()
    return (
        bets["season"].astype(str)
        + "-"
        + iso["year"].astype(str)
        + "W"
        + iso["week"].astype(str).str.zfill(2)
    ).to_numpy()


def _metric_stats(bets, col, prefix, iid_clusters, week, suppress_ci):
    vals = bets[col].to_numpy()
    out = {f"{prefix}_mean": float(np.mean(vals))}
    if suppress_ci:
        out.update({f"{prefix}_ci_iid_lo": np.nan, f"{prefix}_ci_iid_hi": np.nan,
                    f"{prefix}_ci_week_lo": np.nan, f"{prefix}_ci_week_hi": np.nan})
    else:
        lo, hi = bootstrap_mean_ci(vals, clusters=iid_clusters)
        out[f"{prefix}_ci_iid_lo"], out[f"{prefix}_ci_iid_hi"] = lo, hi
        lo, hi = bootstrap_mean_ci(vals, clusters=week)
        out[f"{prefix}_ci_week_lo"], out[f"{prefix}_ci_week_hi"] = lo, hi
    per_season, loo_min, loo_max = loso_jackknife(vals, bets["season"].to_numpy())
    out[f"{prefix}_loso_min"], out[f"{prefix}_loso_max"] = loo_min, loo_max
    return out, per_season


def summarize(
    bets: pd.DataFrame,
    label: str,
    *,
    theta=None,
    commission=None,
    roi: bool = True,
    gross: bool = False,
    beat: bool = False,
    iid_cluster_col: str | None = None,
) -> tuple[dict, list[dict]]:
    """One summary row plus per-season rows for a set of taken bets."""
    n = len(bets)
    week = _week_clusters(bets)
    iid = bets[iid_cluster_col].to_numpy() if iid_cluster_col else None
    suppress = n < MIN_N_FOR_CI

    row = {
        "label": label,
        "theta": theta,
        "commission": commission,
        "n_bets": n,
        "flag": "INSUFFICIENT_N" if suppress else "",
    }
    ev_stats, ev_per_season = _metric_stats(bets, "close_ev", "close_ev", iid, week, suppress)
    row.update(ev_stats)
    roi_per_season = {}
    if roi:
        roi_stats, roi_per_season = _metric_stats(bets, "ret", "roi", iid, week, suppress)
        row.update(roi_stats)
    if gross:
        row["close_ev_gross_mean"] = float(bets["close_ev_gross"].mean())
        row["roi_gross_mean"] = float(bets["ret_gross"].mean())
    if beat:
        valid = bets["beat_close"].dropna()
        row["beat_close_rate"] = float(valid.mean()) if len(valid) else np.nan
        row["beat_close_n"] = int(len(valid))

    req = required_n(row["close_ev_mean"])
    row["required_n"] = math.inf if math.isinf(req) else int(math.ceil(req))
    row["n_verdict"] = (
        "sufficient" if n >= req else "insufficient"
    ) + " to confirm an edge of the observed size"

    season_rows = [
        {
            "label": label,
            "theta": theta,
            "commission": commission,
            "season": s,
            "n_bets": int((bets["season"] == s).sum()),
            "close_ev_mean": ev_per_season[s],
            "roi_mean": roi_per_season.get(s, np.nan),
        }
        for s in sorted(ev_per_season)
    ]
    return row, season_rows


# ---------------------------------------------------------------------------
# Full computation
# ---------------------------------------------------------------------------

def compute_all(df: pd.DataFrame) -> dict:
    summary, per_season = [], []

    def add(bets, label, **kw):
        row, srows = summarize(bets, label, **kw)
        summary.append(row)
        per_season.extend(srows)
        return row

    b0 = baseline0(df)
    b0_row = add(
        b0, "B0 all selections @ PS early",
        roi=False, beat=True, iid_cluster_col="match_id",
    )

    for theta in THETAS:
        add(baseline1a(df, theta), "B1a devig-PS-early vs Max", theta=theta)

    for c in COMMISSIONS:
        for theta in THETAS:
            add(
                baseline1b(df, theta, c), "B1b devig-PS-early vs BFE",
                theta=theta, commission=c, gross=True,
            )

    preds = predict_matches(df)
    for theta in THETAS:
        add(baseline2(df, preds, theta, "ps"), "B2 Poisson vs PS early", theta=theta, beat=True)
    for c in COMMISSIONS:
        for theta in THETAS:
            add(
                baseline2(df, preds, theta, "bfe", c), "B2 Poisson vs BFE",
                theta=theta, commission=c, gross=True, beat=True,
            )

    # Model quality diagnostics on ALL predicted matches (spec section 7.3).
    merged = df.merge(preds, on="match_id", how="inner")
    outcome = merged["ftr"].map(OUTCOME_IDX).to_numpy()
    lls = {
        "uniform (1/3, 1/3, 1/3)": log_loss(np.full((len(merged), 3), 1 / 3), outcome),
        "toy Poisson model": log_loss(merged[["p_h", "p_d", "p_a"]].to_numpy(), outcome),
        "de-vigged Pinnacle early": log_loss(_devig_cols(merged, "ps"), outcome),
        "de-vigged Pinnacle close": log_loss(_devig_cols(merged, "psc"), outcome),
    }
    n_pinnacle = int(df["pinnacle_complete"].sum())
    diagnostics = pd.DataFrame(
        {"probability_source": list(lls), "log_loss": [round(v, 4) for v in lls.values()]}
    )

    return {
        "summary": pd.DataFrame(summary),
        "per_season": pd.DataFrame(per_season),
        "diagnostics": diagnostics,
        "log_losses": lls,
        "b0_mean_close_ev": b0_row["close_ev_mean"],
        "n_matches": len(df),
        "n_pinnacle": n_pinnacle,
        "n_predicted": len(preds),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "n_bfe_subset": int(
            (df["pinnacle_complete"] & df[["bfe_h", "bfe_d", "bfe_a"]].notna().all(axis=1)).sum()
        ),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(x, dp=4):
    if x is None or x is pd.NA:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if math.isnan(x):
            return ""
        if math.isinf(x):
            return "inf"
        if float(x).is_integer() and abs(x) >= 1000:
            return str(int(x))
        return f"{x:.{dp}f}"
    return str(x)


def _md_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(k)) for k, _ in cols) + " |")
    return "\n".join(lines)


def _ci(row, prefix, scheme):
    lo, hi = row.get(f"{prefix}_ci_{scheme}_lo"), row.get(f"{prefix}_ci_{scheme}_hi")
    if lo is None or (isinstance(lo, float) and math.isnan(lo)):
        return "suppressed"
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _loso(row, prefix):
    return f"[{_fmt(row.get(f'{prefix}_loso_min'))}, {_fmt(row.get(f'{prefix}_loso_max'))}]"


def _rows(summary: pd.DataFrame, label: str) -> list[dict]:
    return summary[summary["label"] == label].to_dict("records")


def _main_cols(*, roi=True, gross=False, beat=False, theta=True, commission=False):
    cols = []
    if theta:
        cols.append(("theta", "theta"))
    if commission:
        cols.append(("commission", "commission"))
    cols += [
        ("n_bets", "n bets"),
        ("close_ev_mean", "mean close_EV"),
        ("ci_ev_iid", "95% CI (i) iid"),
        ("ci_ev_week", "95% CI (ii) week-cluster"),
        ("loso_ev", "LOSO range (iii)"),
    ]
    if gross:
        cols.append(("close_ev_gross_mean", "close_EV gross"))
    if roi:
        cols += [
            ("roi_mean", "ROI"),
            ("ci_roi_iid", "ROI CI (i)"),
            ("ci_roi_week", "ROI CI (ii)"),
        ]
    if gross:
        cols.append(("roi_gross_mean", "ROI gross"))
    if beat:
        cols.append(("beat_close_rate", "beat-close rate"))
    cols += [("required_n", "required n"), ("n_verdict", "verdict"), ("flag", "flag")]
    return cols


def _expand(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        r = dict(r)
        for key in ("theta", "commission"):
            v = r.get(key)
            if v is not None and v == v:
                r[key] = f"{v:g}"
        r["ci_ev_iid"] = _ci(r, "close_ev", "iid")
        r["ci_ev_week"] = _ci(r, "close_ev", "week")
        r["loso_ev"] = _loso(r, "close_ev")
        if "roi_mean" in r and r.get("roi_mean") == r.get("roi_mean"):
            r["ci_roi_iid"] = _ci(r, "roi", "iid")
            r["ci_roi_week"] = _ci(r, "roi", "week")
        out.append(r)
    return out


def _correlation_penalty_notes(summary: pd.DataFrame) -> list[str]:
    notes = []
    for r in summary.to_dict("records"):
        lo_i, hi_i = r.get("close_ev_ci_iid_lo"), r.get("close_ev_ci_iid_hi")
        lo_w, hi_w = r.get("close_ev_ci_week_lo"), r.get("close_ev_ci_week_hi")
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (lo_i, hi_i, lo_w, hi_w)):
            continue
        width_i, width_w = hi_i - lo_i, hi_w - lo_w
        if width_w > 1.15 * width_i:
            label = str(r["label"])
            if r["theta"] is not None and r["theta"] == r["theta"]:
                label += f", theta={r['theta']:g}"
            if r.get("commission") is not None and r["commission"] == r["commission"]:
                label += f", c={r['commission']:g}"
            notes.append(
                f"- {label}: week-cluster CI is {width_w / width_i:.2f}x the iid width "
                f"({_fmt(width_w)} vs {_fmt(width_i)}) -- the same-week correlation penalty made visible."
            )
    return notes


def render(bundle: dict, gates: list[tuple[str, str, str]]) -> dict[str, str]:
    """Render all generated files as {relative_path: content}."""
    summary: pd.DataFrame = bundle["summary"]
    date_span = f"{bundle['date_min'].date()} to {bundle['date_max'].date()}"

    md = []
    md.append("# Results\n")
    md.append("*Generated by `python -m clv.run` -- never hand-edited.*\n")
    md.append(
        f"**Dataset:** 14 EPL seasons, {bundle['n_matches']:,} matches, {date_span}. "
        f"**Pinnacle-complete:** {bundle['n_pinnacle']:,} matches (the CLV population). "
        f"**Exchange subset (BFE x Pinnacle):** {bundle['n_bfe_subset']} matches. "
        f"**Benchmark:** de-vigged (multiplicative) Pinnacle close.\n"
    )
    md.append(
        "**Reading guide.** `close_EV = p*_close x O_taken - 1`: expected profit per unit if the "
        "de-vigged Pinnacle close is the true probability. CI schemes: (i) iid bootstrap over bets "
        "(over matches for Baseline 0, whose three selections per match are mechanically correlated), "
        "(ii) cluster bootstrap over (season, ISO-week) fixture blocks, (iii) leave-one-season-out "
        "range of means. `required n ~ (1.4/edge)^2` is the ~80%-power heuristic for the observed "
        "edge size. Rows with fewer than 30 bets are flagged `INSUFFICIENT_N` and their bootstrap "
        "CIs suppressed. B = 10,000 resamples, seed 42. All numbers rounded to 4 dp.\n"
    )

    md.append("## Baseline 0 -- instrument calibration (market drift)\n")
    md.append(
        "Every selection (H, D and A) of every Pinnacle-complete match 'taken' at the Pinnacle "
        "early price and measured against the de-vigged Pinnacle close. CLV-only by design -- "
        "backing all three outcomes is not a strategy; this row calibrates the instrument. "
        "Expected: slightly negative (margin share plus early-to-close drift).\n"
    )
    md.append(_md_table(_expand(_rows(summary, "B0 all selections @ PS early")),
                        _main_cols(roi=False, beat=True, theta=False)) + "\n")

    md.append("## Baseline 1a -- de-vigged Pinnacle early vs market-best bookmaker price\n")
    md.append(
        "Value rule `p_model x O_avail >= 1 + theta` with the de-vigged Pinnacle early price as "
        "the model and the market-best price (`Max`, `BbMx` pre-2019/20) as the available price; "
        "at most one selection per match. This replicates a KNOWN effect (soft books lagging the "
        "sharp book): positive CLV here demonstrates the instrument works -- it is NOT a "
        "discovered edge, and `Max` prices are frequently not executable at size.\n"
    )
    md.append(_md_table(_expand(_rows(summary, "B1a devig-PS-early vs Max")), _main_cols()) + "\n")

    md.append("## Baseline 1b -- de-vigged Pinnacle early vs Betfair Exchange early\n")
    md.append(
        f"Same rule on the {bundle['n_bfe_subset']}-match 2024/25-2025/26 subset with non-null "
        "exchange and Pinnacle prices. Selection and net figures use commission-adjusted odds "
        "`O_eff = 1 + (O-1)(1-c)`; gross (c=0) figures on the same bets shown for transparency. "
        "ROI is settled at the quoted exchange price with commission deducted from winnings.\n"
    )
    md.append(_md_table(_expand(_rows(summary, "B1b devig-PS-early vs BFE")),
                        _main_cols(gross=True, commission=True)) + "\n")

    md.append("## Baseline 2 -- toy walk-forward Poisson model (the real test)\n")
    md.append(
        f"Recency-weighted (390-day half-life), shrinkage k=10, walk-forward, no lookahead "
        f"(gate G6). Coverage: {bundle['n_predicted']:,} of {bundle['n_pinnacle']:,} "
        f"Pinnacle-complete matches predicted "
        f"({bundle['n_predicted'] / bundle['n_pinnacle']:.4f}); 2012/13 is burn-in and both teams "
        "need >= 19 prior matches, which excludes newly promoted teams' early fixtures (a real "
        "selection effect -- see METHODOLOGY).\n"
    )
    md.append("### Primary run -- taken at Pinnacle early quoted odds (gross; same-source beat-close)\n")
    md.append(_md_table(_expand(_rows(summary, "B2 Poisson vs PS early")),
                        _main_cols(beat=True)) + "\n")
    md.append("### Secondary run -- taken at Betfair Exchange early odds (2024/25-2025/26)\n")
    md.append("Beat-close here compares BFE early vs BFEC close (same source), where the close exists.\n")
    md.append(_md_table(_expand(_rows(summary, "B2 Poisson vs BFE")),
                        _main_cols(gross=True, commission=True, beat=True)) + "\n")

    md.append("### Model quality diagnostics (all predicted matches)\n")
    md.append(_md_table(bundle["diagnostics"].to_dict("records"),
                        [("probability_source", "probability source"), ("log_loss", "log-loss")]) + "\n")
    lls = bundle["log_losses"]
    md.append(
        f"Ordering check (gate G5): close ({_fmt(lls['de-vigged Pinnacle close'])}) <= "
        f"early ({_fmt(lls['de-vigged Pinnacle early'])}) < model "
        f"({_fmt(lls['toy Poisson model'])}) < uniform ({_fmt(lls['uniform (1/3, 1/3, 1/3)'])}) -- "
        "as expected: the toy model carries real signal but stays well short of the market, and "
        "does not beat the close (no lookahead leakage).\n"
    )

    md.append("## Correlation penalty\n")
    notes = _correlation_penalty_notes(summary)
    if notes:
        md.append(
            "Week-cluster CIs materially wider (>1.15x) than iid CIs for the rows below; "
            "same-week fixtures are not independent evidence:\n"
        )
        md.extend(notes)
        md.append("")
    else:
        md.append("No row shows a week-cluster CI more than 1.15x wider than its iid CI.\n")

    md.append("## Per-season mean close_EV\n")
    per_season = bundle["per_season"]
    for label in summary["label"].unique():
        sub = per_season[per_season["label"] == label]
        seasons = sorted(sub["season"].unique())
        variants = sub[["theta", "commission"]].drop_duplicates().to_dict("records")

        def _vname(v):
            name = ""
            if v["theta"] == v["theta"] and v["theta"] is not None:
                name += f"theta={v['theta']}"
            if v["commission"] == v["commission"] and v["commission"] is not None:
                name += f", c={v['commission']}"
            return name or "close_EV"

        rows = []
        for s in seasons:
            row = {"season": s}
            for v in variants:
                mask = (sub["season"] == s)
                if v["theta"] is not None and v["theta"] == v["theta"]:
                    mask &= sub["theta"] == v["theta"]
                if v["commission"] is not None and v["commission"] == v["commission"]:
                    mask &= sub["commission"] == v["commission"]
                cell = sub[mask]
                row[_vname(v)] = (
                    f"{_fmt(cell['close_ev_mean'].iloc[0])} (n={int(cell['n_bets'].iloc[0])})"
                    if len(cell)
                    else ""
                )
            rows.append(row)
        md.append(f"### {label}\n")
        md.append(_md_table(rows, [("season", "season")] + [(_vname(v), _vname(v)) for v in variants]) + "\n")

    md.append("## Gate checklist (data gates, evaluated on this run's data)\n")
    md.append(_md_table(
        [{"gate": g, "status": s, "detail": d} for g, s, d in gates],
        [("gate", "gate"), ("status", "status"), ("detail", "detail")],
    ) + "\n")
    md.append(
        "G7 (determinism, double-run hash compare), G8 (pytest) and G9 (docs) are evaluated at "
        "run time by `python -m clv.run` and printed on its console.\n"
    )

    files = {"RESULTS.md": "\n".join(md)}

    csv_summary = summary.copy()
    num_cols = csv_summary.select_dtypes(include=[float]).columns
    csv_summary[num_cols] = csv_summary[num_cols].round(4)
    files["results/summary.csv"] = csv_summary.to_csv(index=False)

    csv_season = per_season.copy()
    for col in ["close_ev_mean", "roi_mean"]:
        csv_season[col] = csv_season[col].astype(float).round(4)
    files["results/per_season.csv"] = csv_season.to_csv(index=False)

    files["results/diagnostics.csv"] = bundle["diagnostics"].to_csv(index=False)
    return files
