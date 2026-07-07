"""CLI entry point: python -m clv.run [--force-download]

Downloads (cache-aware), re-verifies the Phase 0 data facts, runs every
baseline with the section-7 statistics, writes results/*.csv and RESULTS.md,
and evaluates the acceptance gates G1-G10. Any gate failure HALTs with a
non-zero exit code and a precise report; nothing is 'fixed' to look right.
"""

import argparse
import hashlib
import sys

import pandas as pd

from clv import RESULTS_DIR, ROOT
from clv.baselines import predict_matches
from clv.devig import devig
from clv.load import load_matches
from clv.report import compute_all, render


def _g3_devig_check(df) -> str:
    details = []
    for name, prefix in [("PS", "ps"), ("PSC", "psc"), ("BFE", "bfe"), ("BFEC", "bfec")]:
        cols = [f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]
        sub = df[df[cols].notna().all(axis=1)]
        p_h, p_d, p_a, booksum = devig(*(sub[c].to_numpy() for c in cols))  # raises on anomaly
        max_err = float(abs(p_h + p_d + p_a - 1.0).max())
        assert max_err < 1e-9, f"{name} de-vig triple deviates from 1 by {max_err}"
        details.append(f"{name} booksum [{booksum.min():.4f}, {booksum.max():.4f}]")
    return "; ".join(details)


def _g6_no_lookahead_check(df) -> None:
    target = df[df["date"] == pd.Timestamp("2018-01-01")].iloc[[0]]
    base = predict_matches(df, targets=target)
    fake = target.iloc[0].copy()
    fake["match_id"], fake["pinnacle_complete"] = 999_999, False
    fake["date"] = fake["date"] + pd.Timedelta(days=3)
    fake["fthg"], fake["ftag"], fake["ftr"] = 30, 0, "H"
    injected = pd.concat([df, fake.to_frame().T], ignore_index=True)
    after = predict_matches(injected, targets=target)
    same = all(
        base.iloc[0][c] == after.iloc[0][c] for c in ["p_h", "p_d", "p_a"]
    )
    assert same, "prediction changed after future-match injection -- lookahead leak"


def _g10_network_isolation() -> None:
    offenders = []
    for path in sorted((ROOT / "src" / "clv").glob("*.py")):
        if path.name == "download.py":
            continue
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("import requests") or stripped.startswith("from requests"):
                offenders.append(path.name)
    assert not offenders, f"requests imported outside download.py: {offenders}"


def _g9_docs_check() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in ["CLV", "Pinnacle", "python -m clv.run", "METHODOLOGY.md", "RESULTS.md"]:
        assert marker in readme, f"README.md missing required element: {marker}"
    meth = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    limitation_markers = [
        "Friday",            # 1. early price is a snapshot, not a true open
        "Shin",              # 2. multiplicative de-vig limitation
        "not executable",    # 3. Max prices / limited accounts
        "2026-01-17",        # 4. Pinnacle left the dataset
        "cluster",           # 5. correlation / effective sample size
        "Single league",     # 6. no automatic generalization
        "promoted",          # 7. Baseline 2 selection effect
        "commission",        # 8. exchange commission scenarios
    ]
    for marker in limitation_markers:
        assert marker in meth, f"METHODOLOGY.md missing limitation marker: {marker}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CLV measurement harness")
    parser.add_argument("--force-download", action="store_true",
                        help="re-fetch the raw CSVs even if cached")
    args = parser.parse_args(argv)

    gates: list[tuple[str, str, str]] = []

    def gate(name: str, fn) -> None:
        try:
            detail = fn() or ""
            gates.append((name, "PASS", detail))
        except AssertionError as exc:
            gates.append((name, "FAIL", str(exc)))
            _report(gates)
            print(f"\nHALT: gate {name} failed -- investigate before trusting any output.")
            sys.exit(1)

    print("== download ==")
    from clv.download import download_all  # the only networked module
    download_all(force=args.force_download)

    print("\n== Phase 0: re-verify data facts ==")
    from clv.verify import run_verification
    if not run_verification():
        print("\nHALT: Phase 0 fact verification failed.")
        return 1

    print("\n== load ==")
    df = load_matches()

    def _g1():
        counts = df.groupby("season").size()
        return f"{len(df)} rows, {counts.min()}-{counts.max()} per season, " \
               f"{df['date'].min().date()}..{df['date'].max().date()}, " \
               f"{len(set(df['home']) | set(df['away']))} teams"

    gate("G1 load", _g1)
    gate("G2 pinnacle subset", lambda: f"pinnacle_complete={int(df['pinnacle_complete'].sum())}")
    gate("G3 de-vig", lambda: _g3_devig_check(df))

    print("\n== baselines + statistics (this takes a minute) ==")
    bundle = compute_all(df)

    def _g4():
        m = bundle["b0_mean_close_ev"]
        assert -0.06 <= m <= -0.005, f"Baseline 0 mean close_EV {m:.4f} outside [-0.06, -0.005]"
        return f"mean close_EV {m:.4f}"

    def _g5():
        ll = bundle["log_losses"]
        close, early = ll["de-vigged Pinnacle close"], ll["de-vigged Pinnacle early"]
        model, uniform = ll["toy Poisson model"], ll["uniform (1/3, 1/3, 1/3)"]
        assert model < uniform, f"model {model:.4f} fails to beat uniform {uniform:.4f} -- bug"
        assert model > close, f"model {model:.4f} beats the close {close:.4f} -- lookahead suspected"
        assert close <= early, f"close {close:.4f} > early {early:.4f} -- ordering broken"
        return f"close {close:.4f} <= early {early:.4f} < model {model:.4f} < uniform {uniform:.4f}"

    gate("G4 baseline 0 range", _g4)
    gate("G5 model sanity", _g5)
    gate("G6 no lookahead", lambda: _g6_no_lookahead_check(df))
    gate("G10 network isolation", lambda: _g10_network_isolation())

    print("== render + determinism check ==")
    files_a = render(bundle, gates)
    bundle_b = compute_all(df)  # full second run for gate G7
    files_b = render(bundle_b, gates)

    def _g7():
        for name in files_a:
            h_a = hashlib.sha256(files_a[name].encode()).hexdigest()
            h_b = hashlib.sha256(files_b[name].encode()).hexdigest()
            assert h_a == h_b, f"{name} differs between two consecutive runs"
        return f"{len(files_a)} generated files byte-identical across two full runs"

    gate("G7 determinism", _g7)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files_a.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"  wrote {name}")

    print("\n== pytest ==")
    import pytest

    def _g8():
        code = pytest.main(["-q", str(ROOT / "tests")])
        assert code == 0, f"pytest exit code {code}"
        return "all tests green"

    gate("G8 tests", _g8)
    gate("G9 docs", lambda: _g9_docs_check())

    _report(gates)
    print("\nAll gates passed. Results: RESULTS.md, results/*.csv")
    return 0


def _report(gates) -> None:
    print("\n== ACCEPTANCE GATES ==")
    for name, status, detail in gates:
        line = f"{name:<24} {status}"
        if detail:
            line += f"  [{detail}]"
        print(line)


if __name__ == "__main__":
    sys.exit(main())
