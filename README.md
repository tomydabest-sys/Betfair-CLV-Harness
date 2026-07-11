# Betfair/Pinnacle CLV Harness

A **closing-line-value (CLV) measurement harness** for English Premier League
match odds (1X2), backtested on 14 seasons of free historical data from
[football-data.co.uk](https://www.football-data.co.uk/). It is a measurement
instrument, not a betting system: it takes a model's probabilities, identifies
which selections that model would have taken at an early price, and measures —
net of friction, with cluster-aware statistics — whether those taken prices
beat the closing line. A null result is a successful outcome, and the null
result is what it found.

## What is CLV, and why the Pinnacle close?

CLV asks: *were the prices you took better than the final pre-kickoff market
price?* The closing line embeds the most information of any price, and the
de-vigged **Pinnacle** close specifically is the standard proxy for the true
outcome probability — Pinnacle takes sharp action, runs low margins, and does
not ban winners. Beating the close consistently is the strongest known early
evidence of edge; it shows up hundreds of bets before realised profit can be
distinguished from variance. The primary metric here is
`close_EV = p*_close × O_taken − 1`: expected profit per unit staked if the
de-vigged Pinnacle close is the truth.

## Quickstart (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
python -m clv.run
```

The first run downloads the 14 season CSVs (~2 MB) into `data/raw/` (cached
thereafter; `python -m clv.run --force-download` re-fetches), re-verifies
every hard-coded data fact against the files, runs all baselines twice to
prove byte-identical determinism, regenerates [RESULTS.md](RESULTS.md) and
`results/*.csv`, runs the test suite, and prints the G1–G10 acceptance-gate
checklist. Run `pytest` for the tests alone.

## Headline results

Data snapshot downloaded **2026-07-07**, covering 5,320 matches from
**2012-08-18 to 2026-05-24** (5,150 with complete Pinnacle prices — Pinnacle
left the dataset 2026-01-17). Full tables with all three CI schemes, ROI,
per-season splits and commission scenarios are in [RESULTS.md](RESULTS.md).

| Baseline (what it asks) | Mean close_EV | Read |
|---|---|---|
| **B0** — every selection at Pinnacle early (calibration) | **−0.0237** [−0.0249, −0.0225] | Instrument calibrated: early prices lose ~2.4% to the close, as expected |
| **B1a** — Pinnacle-early model vs best bookmaker price, θ=0.05 (n=968) | **+0.0900** [+0.0792, +0.1009] | Known soft-book-lag effect reproduced — instrument works; not a discovered edge, and rarely executable at size |
| **B1b** — same vs Betfair Exchange, 6% commission, θ=0.02 (n=92) | **+0.0051** [−0.0198, +0.0299] | Sharp-vs-exchange gap barely survives 6% commission; sample far too small to confirm |
| **B2** — toy Poisson model vs Pinnacle early, θ=0.05 (n=3,714) | **−0.0218** [−0.0255, −0.0180] | **The real test: no edge.** The model's picks lose ~2.2% to the close, beating it only 47.5% of the time |
| **B2** — toy Poisson model vs exchange, 2% commission, θ=0.05 (n=495) | **+0.0020** [−0.0062, +0.0098] | Indistinguishable from zero gross of Pinnacle's margin; negative at 6% commission |

CIs shown are the week-cluster bootstrap (scheme ii). Realised ROI is reported
separately in RESULTS.md and is never mixed with CLV.

## Honest conclusion

**No edge found: the toy Poisson model does not beat the de-vigged Pinnacle
close (−2.2% close_EV) — the harness's calibration and known-effect baselines
pass, so that null is a measurement, not a malfunction.**

## Edge hunt (v2)

A pre-registered follow-up hunt (`python -m clv.hunt`, results in
[HUNT.md](HUNT.md)) extended the search with a dev/eval split at 2017-08-01:
hyperparameters chosen on the development window only, verdicts taken only
from the frozen evaluation window.

- **Model ladder:** venue-split strengths and a shots-on-target proxy both
  *worsen* dev log-loss; blending the model with the de-vigged Pinnacle early
  price selects **λ = 1.0 — the pure market**. This model family contains no
  information the market price doesn't already carry.
- **Structural probes:** all 15 selection × odds-band drift cells are negative
  on the dev window — no favourite–longshot exploit at the early price; zero
  hypotheses even reached the eval stage.
- **Exchange probe:** backing at Betfair Exchange prices shows +0.4% close_EV
  vs the Pinnacle close **only gross of commission**; at the minimum real
  commission (2%) it is −1.0%. A structural fact about vig-free exchange
  prices, not a bettable edge.

**Verdict: no actionable edge.** The instrument works; nothing tested clears
it net of friction.

## Markets extension (v3)

The same protocol, run fresh (no 1X2 verdict reuse) on the two other
Pinnacle markets in the same files — Over/Under 2.5 goals and Asian
handicap (`python -m clv.markets_hunt`, results in
[MARKETS_EXTENSION.md](MARKETS_EXTENSION.md)). These columns only exist from
2019/20, so the extension pre-registers its own dev/eval split at
2022-08-01; AH comparisons are restricted to the 1,541 matches whose
handicap line did not move early→close (a moved line is a different bet),
and AH probabilities are conditional on the bet being decided.

- **Calibration passes in both markets** (O/U −3.0%, AH −2.1% mean close_EV
  — the margin share, as expected), so the instrument transfers.
- **Model ladder:** dev log-loss selects a partial blend (λ<1) in both
  markets, but the blend **does not survive the frozen eval window** — eval
  log-loss decreases monotonically toward the pure market. Same null as the
  1X2 hunt, reached one step later.
- **Drift probes:** zero of 18 pre-registered cells (8 O/U odds bands, 10 AH
  line bands) had a positive dev mean; nothing reached the eval stage.
- **Exchange probes:** the one "edge candidate" (O/U Under at Betfair
  Exchange) exists only gross of commission and dies at 2% — the same
  structural vig-free-exchange fact as the 1X2 hunt, not a bettable edge.

**Verdict: no actionable edge in either market.**

## Shin de-vig benchmark (v3)

METHODOLOGY limitation 2 flagged that multiplicative de-vig doesn't correct
favourite–longshot bias. `python -m clv.shin_compare`
([SHIN_P1.md](SHIN_P1.md)) re-runs Probe P1 with the Pinnacle close
de-vigged by Shin's insider-trading method instead — same cells, same
split, same criteria, only the transform changes. **No cell's verdict
changes.** Shin shifts levels exactly as theory predicts (favourites up,
longshots down; the calibration drifts from −2.4% to −3.1%), but every
negative cell stays negative — if anything, backing longshots early looks
worse under Shin. The multiplicative benchmark was not hiding a
favourite–longshot exploit.

## Continuous drift regression (v3)

`python -m clv.drift_regression`
([DRIFT_REGRESSION.md](DRIFT_REGRESSION.md)) regresses `close_EV` on
`log(odds)` over the Baseline-0 population with week-cluster-robust SEs —
the smooth-trend test the binned P1 probe would dilute. Pre-registered
criteria, same dev/eval split. Under the multiplicative close: no trend
(agrees with P1). Under the Shin close: a **negative slope is confirmed**
(eval −0.0289, CI [−0.0349, −0.0229]) — longshot early prices lose more to
the close, the classic favourite–longshot structure. **Not an edge**: the
fitted line stays below zero across the entire odds range under both
transforms; the trend moves where the loss is deepest, it creates no
winning region.

## Reading further

- [METHODOLOGY.md](METHODOLOGY.md) — exact formulas, baseline specs, the
  statistical treatment, and eight explicit limitations.
- [RESULTS.md](RESULTS.md) — generated by `python -m clv.run`; never
  hand-edited.
- [WRITEUP.md](WRITEUP.md) — a short plain-voice publication draft.

## Repository layout

```
src/clv/               download, load, devig, metrics, baselines, models, stats,
                       report, run, verify, hunt (v2),
                       markets, markets_hunt, shin_compare, drift_regression (v3)
tests/                 pytest suite incl. the no-lookahead gates (G6/HG3/MG5)
data/raw/              downloaded CSVs (gitignored; rebuilt by clv.download)
results/               generated CSV tables (committed)
RESULTS.md             generated v1 report (committed)
HUNT.md                generated v2 edge-hunt report
MARKETS_EXTENSION.md   generated v3 O/U 2.5 + Asian handicap report
SHIN_P1.md             generated v3 Shin-vs-multiplicative comparison
DRIFT_REGRESSION.md    generated v3 continuous drift regression
PROPOSALS.md           ranked candidate extensions (hypotheses only, none executed)
```

Every generated report is produced by its own `python -m clv.<module>`
command, checks byte-identical output across two consecutive in-process
runs, and is never hand-edited.
