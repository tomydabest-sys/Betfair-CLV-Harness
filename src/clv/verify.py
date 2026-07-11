"""Phase 0: re-verify every data fact from the master spec against local files.

Prints a fact-by-fact PASS/FAIL table and exits non-zero on any FAIL.
Operates purely on files already in data/raw/ (run clv.download first).
"""

import sys

import pandas as pd

from clv import SEASONS
from clv.download import notes_path, season_path

OLD_SEASONS = ["1213", "1314", "1415", "1516", "1617", "1718", "1819"]  # BbMx/BbAv era
NEW_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]  # Max/Avg era
BFE_SEASONS = ["2425", "2526"]

PINNACLE_COLS = ["PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]


def _read(season: str) -> pd.DataFrame:
    df = pd.read_csv(season_path(season), encoding="utf-8-sig")
    # Guard against blank trailing lines in the source CSVs.
    return df.dropna(how="all")


def run_verification() -> bool:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))

    frames = {s: _read(s) for s in SEASONS}

    # --- Row counts: exactly 380 per season, 5,320 total.
    counts = {s: len(df) for s, df in frames.items()}
    check(
        "rows per season == 380 (total 5,320)",
        all(c == 380 for c in counts.values()),
        f"total={sum(counts.values())}, off={{s: c for s, c in counts.items() if c != 380}}"
        if any(c != 380 for c in counts.values())
        else f"total={sum(counts.values())}",
    )

    # --- Pinnacle early + closing present in all 14 seasons.
    missing = {
        s: [c for c in PINNACLE_COLS if c not in df.columns] for s, df in frames.items()
    }
    missing = {s: m for s, m in missing.items() if m}
    check("PS*/PSC* columns present all 14 seasons", not missing, str(missing))

    # --- Pinnacle nulls: 0 everywhere except season 2526.
    bad_nulls = {}
    for s, df in frames.items():
        if s == "2526":
            continue
        n = int(df[PINNACLE_COLS].isna().sum().sum())
        if n:
            bad_nulls[s] = n
    check("PS*/PSC* have 0 nulls outside 2526", not bad_nulls, str(bad_nulls))

    # --- 2526 Pinnacle cutoff: nulls only from 2026-01-17 onwards; 210 complete before.
    df26 = frames["2526"].copy()
    dates26 = pd.to_datetime(df26["Date"], dayfirst=True, format="mixed")
    null_mask = df26[PINNACLE_COLS].isna().any(axis=1)
    complete = int((~null_mask).sum())
    cutoff_ok = bool((dates26[null_mask] >= pd.Timestamp("2026-01-17")).all())
    check(
        "2526 Pinnacle nulls all dated >= 2026-01-17",
        cutoff_ok,
        f"null={int(null_mask.sum())}, complete={complete}",
    )
    total_pinnacle = sum(
        int((~f[PINNACLE_COLS].isna().any(axis=1)).sum()) for f in frames.values()
    )
    check(
        "Pinnacle-complete total == 5,150 (+/- 10)",
        abs(total_pinnacle - 5150) <= 10,
        f"exact={total_pinnacle}",
    )

    # --- Market max/avg column generations.
    old_ok = all(
        all(c in frames[s].columns for c in ["BbMxH", "BbMxD", "BbMxA", "BbAvH", "BbAvD", "BbAvA"])
        and not any(c in frames[s].columns for c in ["MaxH", "AvgH"])
        for s in OLD_SEASONS
    )
    check("BbMx*/BbAv* present (and Max*/Avg* absent) 1213-1819", old_ok)
    old_nulls = sum(
        int(frames[s][["BbMxH", "BbMxD", "BbMxA", "BbAvH", "BbAvD", "BbAvA"]].isna().sum().sum())
        for s in OLD_SEASONS
    )
    check("BbMx*/BbAv* have 0 nulls", old_nulls == 0, f"nulls={old_nulls}")
    new_ok = all(
        all(c in frames[s].columns for c in ["MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA"])
        for s in NEW_SEASONS
    )
    check("Max*/Avg* present 1920-2526", new_ok)

    # --- General closing columns only exist from 1920.
    closing_cols = ["B365CH", "MaxCH", "AvgCH"]
    closing_ok = all(
        all(c in frames[s].columns for c in closing_cols) for s in NEW_SEASONS
    ) and not any(
        any(c in frames[s].columns for c in closing_cols) for s in OLD_SEASONS
    )
    check("general closing cols (B365CH/MaxCH/AvgCH) 1920+ only", closing_ok)

    # --- Betfair Exchange columns: 2425 & 2526 only.
    bfe_cols = ["BFEH", "BFED", "BFEA", "BFECH", "BFECD", "BFECA"]
    bfe_ok = all(
        all(c in frames[s].columns for c in bfe_cols) for s in BFE_SEASONS
    ) and not any(
        any(c in frames[s].columns for c in bfe_cols) for s in SEASONS if s not in BFE_SEASONS
    )
    check("BFE*/BFEC* present 2425 & 2526 only", bfe_ok)
    n2425 = int(frames["2425"][bfe_cols].isna().any(axis=1).sum())
    check("BFE*/BFEC* 0 nulls in 2425", n2425 == 0, f"rows with nulls={n2425}")
    bfe_e = int(frames["2526"][["BFEH", "BFED", "BFEA"]].isna().any(axis=1).sum())
    bfe_c = int(frames["2526"][["BFECH", "BFECD", "BFECA"]].isna().any(axis=1).sum())
    check(
        "BFE ~20 / BFEC ~22 null rows in 2526 (tolerance +/- 15)",
        abs(bfe_e - 20) <= 15 and abs(bfe_c - 22) <= 15,
        f"BFE={bfe_e}, BFEC={bfe_c}",
    )

    # --- BFH/BFD/BFA (Betfair Sportsbook) must be distinct columns from BFE*.
    sportsbook = all(
        c in frames["2425"].columns for c in ["BFH", "BFD", "BFA"]
    )
    check("BFH/BFD/BFA (Sportsbook) exist as separate columns", sportsbook)

    # --- Results columns: 0 nulls everywhere.
    res_nulls = sum(
        int(f[["FTHG", "FTAG", "FTR"]].isna().sum().sum()) for f in frames.values()
    )
    check("FTHG/FTAG/FTR 0 nulls all seasons", res_nulls == 0, f"nulls={res_nulls}")
    ftr_vals = set()
    for f in frames.values():
        ftr_vals |= set(f["FTR"].unique())
    check("FTR values are exactly {H, D, A}", ftr_vals == {"H", "D", "A"}, str(ftr_vals))

    # --- Dates parse (mixed formats) and land inside [2012-07-01, 2026-06-30].
    all_dates = []
    parse_ok = True
    for s, f in frames.items():
        try:
            all_dates.append(pd.to_datetime(f["Date"], dayfirst=True, format="mixed"))
        except (ValueError, TypeError):
            parse_ok = False
    check("dates parse with dayfirst mixed format", parse_ok)
    if parse_ok:
        dates = pd.concat(all_dates)
        in_bounds = bool(
            (dates >= pd.Timestamp("2012-07-01")).all()
            and (dates <= pd.Timestamp("2026-06-30")).all()
        )
        check(
            "all dates within [2012-07-01, 2026-06-30]",
            in_bounds,
            f"min={dates.min().date()}, max={dates.max().date()}",
        )

    # --- Team-name tripwire.
    teams = set()
    for f in frames.values():
        teams |= set(f["HomeTeam"].dropna()) | set(f["AwayTeam"].dropna())
    check("distinct team names <= 40", len(teams) <= 40, f"count={len(teams)}")

    # --- Markets extension (v3): Pinnacle O/U 2.5 + Asian handicap facts. ---
    pou_cols = ["P>2.5", "P<2.5", "PC>2.5", "PC<2.5"]
    pah_cols = ["AHh", "AHCh", "PAHH", "PAHA", "PCAHH", "PCAHA"]
    mkt_ok = all(
        all(c in frames[s].columns for c in pou_cols + pah_cols) for s in NEW_SEASONS
    ) and not any(
        any(c in frames[s].columns for c in pou_cols + pah_cols) for s in OLD_SEASONS
    )
    check("Pinnacle O/U + AH cols (incl. closing) 1920+ only", mkt_ok)

    if mkt_ok:
        # O/U nulls: 12 sporadic rows outside the 2526 Pinnacle tail.
        sporadic = 0
        for s in NEW_SEASONS:
            f = frames[s]
            ou_null = f[pou_cols].isna().any(axis=1)
            if s == "2526":
                ps_null = f[PINNACLE_COLS].isna().any(axis=1)
                check(
                    "2526 O/U + AH nulls coincide with the Pinnacle tail",
                    bool((ou_null == ps_null).all())
                    and bool((f[["PAHH", "PAHA", "PCAHH", "PCAHA"]].isna().any(axis=1) == ps_null).all()),
                    f"OU nulls={int(ou_null.sum())}, PS nulls={int(ps_null.sum())}",
                )
            else:
                sporadic += int(ou_null.sum())
                n_ah = int(f[pah_cols].isna().any(axis=1).sum())
                if n_ah:
                    check(f"AH nulls in {s}", False, f"{n_ah} rows")
        check("sporadic O/U nulls before 2526 == 12 (+/- 10)", abs(sporadic - 12) <= 10,
              f"exact={sporadic}")

        # 2-way booksums: Pinnacle pairs inside [1.00, 1.10].
        allnew = pd.concat([frames[s] for s in NEW_SEASONS], ignore_index=True)
        for name, (a, b) in {
            "P O/U early": ("P>2.5", "P<2.5"), "P O/U close": ("PC>2.5", "PC<2.5"),
            "P AH early": ("PAHH", "PAHA"), "P AH close": ("PCAHH", "PCAHA"),
        }.items():
            pair = allnew[[a, b]].dropna()
            bs = 1 / pair[a] + 1 / pair[b]
            check(
                f"{name} booksum within [1.00, 1.10]",
                bool(((bs >= 1.0) & (bs <= 1.10)).all()),
                f"n={len(pair)}, [{bs.min():.4f}, {bs.max():.4f}]",
            )

        # AH lines: quarter-multiples; ~62% unchanged early->close.
        lines = allnew[["AHh", "AHCh"]].dropna()
        check(
            "AH lines are quarter-multiples within [-5, +5]",
            bool(((lines * 4) % 1 == 0).all().all())
            and bool(lines.abs().max().max() <= 5.0),
            f"range [{lines.min().min():g}, {lines.max().max():g}]",
        )
        ah_pair = allnew[pah_cols].dropna()
        unchanged = int((ah_pair["AHh"] == ah_pair["AHCh"]).sum())
        check(
            "AH line unchanged early->close for 1541 rows (+/- 20)",
            abs(unchanged - 1541) <= 20,
            f"exact={unchanged} of {len(ah_pair)}",
        )

        # Exchange O/U + AH: 2425+ only; a handful of wide (illiquid) quotes.
        bfe_mkt = ["BFE>2.5", "BFE<2.5", "BFEC>2.5", "BFEC<2.5",
                   "BFEAHH", "BFEAHA", "BFECAHH", "BFECAHA"]
        bfe_mkt_ok = all(
            all(c in frames[s].columns for c in bfe_mkt) for s in BFE_SEASONS
        ) and not any(
            any(c in frames[s].columns for c in bfe_mkt)
            for s in SEASONS if s not in BFE_SEASONS
        )
        check("BFE O/U + AH cols present 2425 & 2526 only", bfe_mkt_ok)
        if bfe_mkt_ok:
            both = pd.concat([frames[s] for s in BFE_SEASONS], ignore_index=True)
            for name, (a, b), expected in [
                ("BFE O/U early", ("BFE>2.5", "BFE<2.5"), 2),
                ("BFE AH early", ("BFEAHH", "BFEAHA"), 5),
            ]:
                pair = both[[a, b]].dropna()
                bs = 1 / pair[a] + 1 / pair[b]
                n_out = int(((bs < 1.0) | (bs > 1.15)).sum())
                check(
                    f"{name} booksum outliers (>1.15) == {expected} (+/- 10)",
                    abs(n_out - expected) <= 10,
                    f"n={len(pair)}, outliers={n_out}, max={bs.max():.4f}",
                )

    # --- Odds-collection timing statement in notes.txt.
    notes = notes_path().read_text(encoding="utf-8", errors="replace").lower()
    timing_ok = "friday afternoons" in notes and "tuesday afternoons" in notes
    check("notes.txt confirms Friday/Tuesday odds collection", timing_ok)

    # --- Print table.
    print(f"\n{'FACT':<58} RESULT")
    print("-" * 72)
    all_ok = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        line = f"{name:<58} {status}"
        if detail:
            line += f"  [{detail}]"
        print(line)
        all_ok &= ok
    print("-" * 72)
    print("Phase 0 verification:", "ALL PASS" if all_ok else "FAILED -- HALT")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if run_verification() else 1)
