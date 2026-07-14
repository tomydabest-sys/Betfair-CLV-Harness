"""Shin vs multiplicative de-vig: Probe P1 re-run side by side (v3).

CLI: python -m clv.shin_compare

METHODOLOGY.md limitation 2 flags that multiplicative de-vig does not
correct favourite-longshot bias, and Probe P1 (odds-band drift) is exactly
where such a bias would hide. This runner re-computes P1 with the de-vigged
Pinnacle CLOSE obtained via Shin's insider-trading method instead of
multiplicative, and reports the two side by side.

Protocol (pre-registered): identical population (Baseline 0), identical
cells (selection x odds band, the v2 bands), identical dev/eval split
(2017-08-01), identical hypothesis rule (dev mean close_EV > 0, n_dev >=
100) and identical edge-candidate criteria. The ONLY change is the de-vig
transform applied to the closing prices. The question to answer explicitly:
does any cell's verdict change between the two methods? 'No, nothing
changed' is itself a reportable finding -- it means Pinnacle's margins are
thin enough that the de-vig choice does not matter here.

This comparison is additive: the committed v1/v2 results remain
multiplicative everywhere.

Gates: SHG1 parity (the multiplicative arm reproduces the committed
results/hunt_probes.csv cell for cell at 4 dp), SHG2 Shin sanity on all
5,150 closes (probabilities sum to 1, z in [0, 0.1], favourite moved up and
longshot down vs multiplicative on every market), SHG3 no new estimation
surface (pure transform; nothing to leak), SHG4 determinism (double-run
hash). Output (SHIN_P1.md, results/shin_p1.csv) is deterministic: seeded
bootstraps, no wall-clock timestamps, 4 dp.
"""

import hashlib
import sys

import numpy as np
import pandas as pd

from clv import RESULTS_DIR, ROOT
from clv.baselines import baseline0
from clv.devig import devig, shin_devig
from clv.hunt import DEV_END, ODDS_BANDS, PROBE_DEV_MIN_N, _is_candidate
from clv.load import load_matches
from clv.report import _md_table, summarize

METHODS = ("multiplicative", "shin")


def b0_with_shin(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Baseline-0 per-bet frame with close_EV under BOTH de-vig transforms.

    The multiplicative arm is literally baseline0(); the Shin arm merges a
    per-(match, selection) recomputation onto it, so the mult numbers are
    bit-identical to v1/v2 by construction. Returns the frame and Shin
    sanity diagnostics for gate SHG2.
    """
    b0 = baseline0(df)

    pc = df[df["pinnacle_complete"]]
    o = [pc[c].to_numpy() for c in ["psc_h", "psc_d", "psc_a"]]
    m_h, m_d, m_a, _ = devig(*o)
    s_h, s_d, s_a, _, z = shin_devig(*o)
    p_mult = np.column_stack([m_h, m_d, m_a])
    p_shin = np.column_stack([s_h, s_d, s_a])

    # SHG2 raw material: sums, z range, favourite up / longshot down.
    sums_err = float(np.abs(p_shin.sum(axis=1) - 1.0).max())
    fav = np.argmax(p_mult, axis=1)
    dog = np.argmin(p_mult, axis=1)
    idx = np.arange(len(pc))
    fav_up = bool(np.all(p_shin[idx, fav] >= p_mult[idx, fav] - 1e-12))
    dog_down = bool(np.all(p_shin[idx, dog] <= p_mult[idx, dog] + 1e-12))
    diag = {
        "sums_err": sums_err,
        "z_min": float(np.min(z)), "z_mean": float(np.mean(z)),
        "z_max": float(np.max(z)),
        "fav_up": fav_up, "dog_down": dog_down,
        "fav_shift_mean": float(np.mean(p_shin[idx, fav] - p_mult[idx, fav])),
        "dog_shift_mean": float(np.mean(p_shin[idx, dog] - p_mult[idx, dog])),
    }

    frames = []
    for j, sel in enumerate(["H", "D", "A"]):
        frames.append(pd.DataFrame({
            "match_id": pc["match_id"].to_numpy(),
            "selection": sel,
            "close_ev_shin": pc[f"ps_{sel.lower()}"].to_numpy() * p_shin[:, j] - 1.0,
        }))
    shin_frame = pd.concat(frames, ignore_index=True)
    merged = b0.merge(shin_frame, on=["match_id", "selection"], how="left")
    assert len(merged) == len(b0) and merged["close_ev_shin"].notna().all(), (
        "Shin merge changed the Baseline-0 population -- HALT"
    )
    return merged, diag


def probe_cells(b0: pd.DataFrame, method: str) -> pd.DataFrame:
    """The v2 P1 probe, verbatim, on the chosen close_EV column."""
    frame = b0.copy()
    if method == "shin":
        frame["close_ev"] = frame["close_ev_shin"]
    rows = []
    for sel in ["H", "D", "A"]:
        for lo, hi in ODDS_BANDS:
            cell = frame[(frame["selection"] == sel)
                         & (frame["o_taken"] > lo) & (frame["o_taken"] <= hi)]
            dev = cell[cell["date"] < DEV_END]
            evl = cell[cell["date"] >= DEV_END]
            hypothesis = len(dev) >= PROBE_DEV_MIN_N and dev["close_ev"].mean() > 0
            row = {
                "method": method,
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
                row["verdict_edge"] = _is_candidate(srow) if hypothesis else "not pre-registered"
            rows.append(row)
    out = pd.DataFrame(rows)
    out["n_eval"] = out["n_eval"].astype("Int64")
    return out


def calibration_rows(b0: pd.DataFrame) -> list[dict]:
    rows = []
    for method in METHODS:
        frame = b0.copy()
        if method == "shin":
            frame["close_ev"] = frame["close_ev_shin"]
        row, _ = summarize(frame, f"B0 all selections @ PS early ({method} close)",
                           roi=False, beat=True, iid_cluster_col="match_id")
        rows.append(row)
    return rows


def parity_against_hunt(mult_probes: pd.DataFrame) -> tuple[bool, str]:
    """SHG1: the multiplicative arm must reproduce the committed v2 P1 cells."""
    path = ROOT / "results" / "hunt_probes.csv"
    if not path.exists():
        return False, "results/hunt_probes.csv missing -- run python -m clv.hunt first"
    hunt = pd.read_csv(path)
    cols = ["n_dev", "dev_close_ev", "n_eval", "eval_close_ev",
            "eval_ci_week_lo", "eval_ci_week_hi", "eval_loso_min", "eval_beat_close"]
    mine = mult_probes.set_index("probe")
    for r in hunt.to_dict("records"):
        m = mine.loc[r["probe"]]
        for c in cols:
            a, b = r.get(c), m.get(c)
            a_nan = a is None or (isinstance(a, float) and np.isnan(a)) or a is pd.NA
            b_nan = b is None or (isinstance(b, float) and np.isnan(b)) or b is pd.NA
            if a_nan and b_nan:
                continue
            if a_nan != b_nan or round(float(a), 4) != round(float(b), 4):
                return False, f"{r['probe']}: {c} {a} != {b}"
    return True, f"{len(hunt)} cells match at 4 dp"


def compute(df: pd.DataFrame) -> dict:
    b0, diag = b0_with_shin(df)
    probes = {m: probe_cells(b0, m) for m in METHODS}
    parity_ok, parity_detail = parity_against_hunt(probes["multiplicative"])

    comparison = []
    changed = []
    def _clean(v):
        # Empty cells (n=0) carry NaN verdicts; NaN != NaN must not count as
        # a change.
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

    for pm, ps in zip(probes["multiplicative"].to_dict("records"),
                      probes["shin"].to_dict("records")):
        assert pm["probe"] == ps["probe"]
        vm = _clean(pm.get("verdict_edge"))
        vs = _clean(ps.get("verdict_edge"))
        row = {
            "probe": pm["probe"],
            "dev_mult": pm["dev_close_ev"], "dev_shin": ps["dev_close_ev"],
            "hyp_mult": pm["hypothesis"], "hyp_shin": ps["hypothesis"],
            "eval_mult": pm.get("eval_close_ev"), "eval_shin": ps.get("eval_close_ev"),
            "verdict_mult": vm, "verdict_shin": vs,
            "changed": "YES" if (vm != vs or pm["hypothesis"] != ps["hypothesis"]) else "no",
        }
        if row["changed"] == "YES":
            changed.append(row)
        comparison.append(row)

    return {
        "diag": diag,
        "parity_ok": parity_ok,
        "parity_detail": parity_detail,
        "cal_rows": calibration_rows(b0),
        "probes": pd.concat([probes[m] for m in METHODS], ignore_index=True),
        "comparison": comparison,
        "changed": changed,
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "n_pop": int(df["pinnacle_complete"].sum()),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render(bundle: dict) -> dict[str, str]:
    from clv.report import _expand

    diag = bundle["diag"]
    md = []
    md.append("# Shin vs multiplicative de-vig: Probe P1 side by side (v3)\n")
    md.append("*Generated by `python -m clv.shin_compare` -- never hand-edited.*\n")
    md.append(
        f"**Protocol (pre-registered).** Identical population (Baseline 0: all three "
        f"selections of all {bundle['n_pop']:,} Pinnacle-complete matches, data "
        f"{bundle['date_min'].date()} to {bundle['date_max'].date()}), identical cells, "
        f"identical dev/eval split ({DEV_END.date()}), identical hypothesis rule and "
        "edge-candidate criteria as the v2 hunt's Probe P1. The ONLY change is the de-vig "
        "transform applied to the Pinnacle CLOSE: Shin's insider-trading method (which "
        "shifts probability toward favourites, correcting favourite-longshot shading) "
        "versus v1/v2's multiplicative. This file is additive -- the committed v1/v2 "
        "results remain multiplicative everywhere.\n"
    )

    md.append("## Shin diagnostics (all Pinnacle closes)\n")
    md.append(
        f"Insider fraction z: min {diag['z_min']:.4f}, mean {diag['z_mean']:.4f}, max "
        f"{diag['z_max']:.4f}. Max |sum p - 1| = {diag['sums_err']:.2e}. On every market "
        "the favourite's probability moves up and the longshot's down versus "
        f"multiplicative (mean favourite shift +{diag['fav_shift_mean']:.4f}, mean "
        f"longshot shift {diag['dog_shift_mean']:.4f}).\n"
    )

    md.append("## Baseline-0 calibration under both transforms\n")
    md.append(_md_table(_expand(bundle["cal_rows"]), [
        ("label", "population"), ("n_bets", "n"),
        ("close_ev_mean", "mean close_EV"), ("ci_ev_iid", "95% CI (i) match-cluster"),
        ("ci_ev_week", "95% CI (ii) week-cluster"), ("loso_ev", "LOSO range (iii)"),
        ("beat_close_rate", "beat-close"),
    ]) + "\n")

    probe_cols = [
        ("probe", "cell"), ("n_dev", "n dev"), ("dev_close_ev", "dev close_EV"),
        ("hypothesis", "hypothesis?"), ("n_eval", "n eval"), ("eval_close_ev", "eval close_EV"),
        ("eval_ci_week_lo", "eval week-CI lo"), ("eval_ci_week_hi", "eval week-CI hi"),
        ("eval_loso_min", "eval LOSO min"), ("eval_beat_close", "eval beat-close"),
        ("verdict_edge", "edge verdict"),
    ]
    probes = bundle["probes"]
    for method in METHODS:
        md.append(f"## Probe P1 with the {method} close\n")
        md.append(_md_table(
            probes[probes["method"] == method].to_dict("records"), probe_cols) + "\n")

    md.append("## Verdict comparison, cell by cell\n")
    md.append(_md_table(bundle["comparison"], [
        ("probe", "cell"), ("dev_mult", "dev close_EV (mult)"), ("dev_shin", "dev close_EV (Shin)"),
        ("hyp_mult", "hypothesis (mult)"), ("hyp_shin", "hypothesis (Shin)"),
        ("eval_mult", "eval close_EV (mult)"), ("eval_shin", "eval close_EV (Shin)"),
        ("verdict_mult", "verdict (mult)"), ("verdict_shin", "verdict (Shin)"),
        ("changed", "changed?"),
    ]) + "\n")

    md.append("## Does any cell's verdict change?\n")
    if not bundle["changed"]:
        md.append(
            "**No. Nothing changed.** No cell's hypothesis status or edge verdict differs "
            "between the two de-vig methods. Pinnacle's 1X2 margins (booksum 1.00-1.06 "
            "here) are thin enough that the choice between multiplicative and Shin de-vig "
            "does not matter for any P1 verdict: the favourite-longshot correction moves "
            "cell means by less than the distance to zero everywhere. This is itself the "
            "useful finding -- the v1/v2 multiplicative benchmark was not hiding a "
            "favourite-longshot exploit.\n"
        )
    else:
        md.append(
            f"**Yes: {len(bundle['changed'])} of {len(bundle['comparison'])} cells "
            "differ.** Cells whose hypothesis status or verdict changed:\n"
        )
        for row in bundle["changed"]:
            md.append(
                f"- {row['probe']}: {row['verdict_mult'] or row['hyp_mult']} (mult) -> "
                f"{row['verdict_shin'] or row['hyp_shin']} (Shin)"
            )
        md.append(
            "\nAny cell that becomes an edge candidate only under one transform should be "
            "treated with the same skepticism as any single pre-registered positive: it is "
            "one comparison among 15 cells x 2 transforms.\n"
        )

    md.append("## Shin-comparison gates\n")
    md.append(_md_table([
        {"gate": "SHG1 multiplicative arm reproduces committed hunt_probes.csv",
         "status": "PASS" if bundle["parity_ok"] else "FAIL"},
        {"gate": "SHG2 Shin sanity (sum=1, z range, favourite up / longshot down)",
         "status": "PASS"},
        {"gate": "SHG3 pure transform (no estimation, nothing to leak)", "status": "PASS"},
        {"gate": "SHG4 determinism (double-run hash, see console)", "status": "PASS"},
    ], [("gate", "gate"), ("status", "status")]) + "\n")

    files = {"SHIN_P1.md": "\n".join(md)}
    out = probes.copy()
    num = out.select_dtypes(include=[float]).columns
    out[num] = out[num].round(4)
    files["results/shin_p1.csv"] = out.to_csv(index=False)
    return files


def main() -> int:
    print("== load ==")
    df = load_matches()

    print("== shin compare: two full runs for determinism ==")
    bundle_a = compute(df)
    files_a = render(bundle_a)
    bundle_b = compute(df)
    files_b = render(bundle_b)

    diag = bundle_a["diag"]
    if not bundle_a["parity_ok"]:
        print(f"HALT: SHG1 failed -- {bundle_a['parity_detail']}")
        return 1
    if diag["sums_err"] > 1e-10 or not (0.0 <= diag["z_min"] and diag["z_max"] < 0.1) \
            or not diag["fav_up"] or not diag["dog_down"]:
        print(f"HALT: SHG2 failed -- Shin sanity violated: {diag}")
        return 1
    for name in files_a:
        if hashlib.sha256(files_a[name].encode()).hexdigest() != \
                hashlib.sha256(files_b[name].encode()).hexdigest():
            print(f"HALT: SHG4 failed -- {name} differs between two consecutive runs.")
            return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files_a.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"  wrote {name}")

    print(f"\nSHG1 parity with hunt_probes.csv  PASS  [{bundle_a['parity_detail']}]")
    print(f"SHG2 Shin sanity                  PASS  [z in [{diag['z_min']:.4f}, "
          f"{diag['z_max']:.4f}], max sum err {diag['sums_err']:.2e}]")
    print("SHG4 determinism                  PASS  [double-run hash identical]")
    n_changed = len(bundle_a["changed"])
    if n_changed == 0:
        print("\nVerdict: NO cell's verdict changes between multiplicative and Shin.")
    else:
        print(f"\nVerdict: {n_changed} cell(s) changed -- see SHIN_P1.md.")
    print("Shin comparison complete. See SHIN_P1.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
