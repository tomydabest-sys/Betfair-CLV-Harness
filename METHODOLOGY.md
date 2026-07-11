# Methodology

This document specifies exactly what the harness measures, how every number in
[RESULTS.md](RESULTS.md) is computed, and — just as importantly — what the
numbers do **not** mean. The harness is a measurement instrument, not a betting
system; a null result is a successful outcome.

## 1. Data

**Source:** [football-data.co.uk](https://www.football-data.co.uk/), English
Premier League (`E0`) match files, one CSV per season, downloaded from
`https://www.football-data.co.uk/mmz4281/{season}/E0.csv`. Column definitions
are in the site's [notes.txt](https://www.football-data.co.uk/notes.txt).

**Seasons:** a fixed list of 14 — 2012/13 through 2025/26 (380 matches each,
5,320 total). The list is deliberately hard-coded; no auto-discovery.

**Columns used:**

| Tidy name | Source column(s) | Meaning |
|---|---|---|
| `ps_h/d/a` | `PSH/PSD/PSA` | Pinnacle early (non-closing) 1X2 odds |
| `psc_h/d/a` | `PSCH/PSCD/PSCA` | Pinnacle closing 1X2 odds |
| `max_h/d/a` | `MaxH/...` (2019/20+), `BbMxH/...` (before) | Market-best bookmaker price |
| `avg_h/d/a` | `AvgH/...`, `BbAvH/...` | Market-average bookmaker price |
| `bfe_h/d/a` | `BFEH/BFED/BFEA` | Betfair **Exchange** early odds (2024/25+ only) |
| `bfec_h/d/a` | `BFECH/BFECD/BFECA` | Betfair **Exchange** closing odds (2024/25+ only) |
| `fthg, ftag, ftr` | `FTHG, FTAG, FTR` | Full-time result |

`BFH/BFD/BFA` are the Betfair **Sportsbook** — a different product — and are
never used. The two market-best column generations (`BbMx*` up to 2018/19,
`Max*` from 2019/20) are normalized to one schema in the loader.

**Pinnacle cutoff.** Pinnacle columns are null for the 170 matches of season
2025/26 dated **2026-01-17** onwards (Pinnacle left the dataset mid-January
2026). The Pinnacle-complete population is therefore **5,150 matches**, and
every Pinnacle-benchmarked analysis runs on exactly that population.

Every one of these facts is re-verified against the live files on each run
(`python -m clv.verify`, also embedded in `python -m clv.run`); a mismatch
halts the harness rather than being worked around.

## 2. Why the closing line, and why Pinnacle

The closing line is the last price before kickoff — the market's most
information-rich estimate. Pinnacle takes sharp action, runs low margins and
does not ban winners, so its de-vigged close is the standard proxy for the
true outcome probability in the academic and professional literature.
Consistently obtaining prices that beat the close ("positive CLV") is the
strongest known early evidence of edge — it shows up long before realised
profit separates from variance.

## 3. Definitions

### 3.1 De-vig (multiplicative)

For quoted decimal odds `O_H, O_D, O_A`: implied probabilities `q_i = 1/O_i`
sum to the booksum (overround, observed 1.00–1.06 here; the harness halts
outside [1.00, 1.15]); de-vigged probabilities are `p_i = q_i / booksum`.

### 3.2 Close-implied EV — the primary CLV metric

For a selection taken at odds `O_taken`, with de-vigged Pinnacle closing
probability `p*_close`:

```
close_EV = p*_close × O_taken − 1
```

This is expected profit per unit staked *if the de-vigged close is the true
probability*. It is commission-free by construction when `O_taken` is a
bookmaker price; when `O_taken` is an exchange price both commission-adjusted
and gross variants are reported.

### 3.3 Beat-the-close rate — secondary, same-source only

`1` if the taken quoted odds exceed the closing quoted odds **from the same
book** (Pinnacle early vs Pinnacle close; Betfair Exchange early vs its
close). Never computed across different sources, because it would then mix
two different margin structures.

### 3.4 Exchange commission

Commission `c` applies to net winnings: effective back odds
`O_eff = 1 + (O − 1)(1 − c)`. Two scenarios are reported everywhere exchange
prices are used: **c = 0.02** (Smarkets) and **c = 0.06** (Betfair standard,
post-June-2026), plus the gross (c = 0) figure for transparency. Raw exchange
odds in the data are gross of commission.

### 3.5 Realised ROI — kept separate from CLV

Flat 1-unit stakes: return is `O_taken − 1` on a win (bookmaker), or
`(O_quoted − 1)(1 − c)` on a win (exchange), and −1 on a loss. ROI is the mean
return. CLV lives in de-vigged probability space; ROI is a realised
simulation at executable prices. They are never blended into one number.

### 3.6 Value rule

Given model probability `p_model` and available price `O_avail`
(commission-adjusted if exchange): take iff `p_model × O_avail ≥ 1 + θ`, at
θ ∈ {0.02, 0.05, 0.10}. At most **one selection per match** — H/D/A are
mutually exclusive outcomes, so if several clear the threshold only the
highest `p_model × O_avail` is taken (anything else double-counts).

## 4. The three baselines

**Baseline 0 — instrument calibration.** Every selection of every
Pinnacle-complete match "taken" at the Pinnacle early price, measured against
the de-vigged Pinnacle close. No value rule, no ROI (backing all three
outcomes is not a strategy). Expected result: slightly negative mean close_EV
(≈ margin share + early→close drift); the harness halts outside
[−0.06, −0.005]. This row proves the pipeline's sign conventions and de-vig
are right.

**Baseline 1 — cross-book disagreement (instrument demo).** Model = de-vigged
Pinnacle early probabilities. 1a: available price = market-best bookmaker
price, all 5,150 matches, gross. 1b: available price = Betfair Exchange
early, commission-adjusted, on the 590-match 2024/25–2025/26 subset with both
exchange and Pinnacle prices. **This replicates a known market phenomenon** —
soft books lag the sharp book — so positive CLV here demonstrates the
instrument works; it is **not** a discovered edge. `Max` prices are
frequently **not executable** at meaningful size: soft bookmakers limit or
close winning accounts.

**Baseline 2 — toy Poisson model (the real test).** A deliberately simple,
fully specified, walk-forward goals model:

- Training data for a match at date `t`: every match dated **strictly before**
  `t`, pooled across seasons.
- Recency weight `w = 0.5^(Δdays / 390)` (390-day half-life).
- League baselines: weighted mean home goals `μ_H`, weighted mean away goals
  `μ_A`, `ḡ = (μ_H + μ_A)/2`.
- Team strength with shrinkage `k = 10`, venue ignored:
  `scored_rate = (Σ w·scored + k·ḡ) / (Σ w + k)` (conceded analogously);
  `attack = scored_rate/ḡ`, `defence = conceded_rate/ḡ`.
- Match rates `λ_H = μ_H · attack_home · defence_away` and
  `λ_A = μ_A · attack_away · defence_home`, clipped to [0.2, 6.0].
- Probabilities from an independent-Poisson 11×11 scoreline grid (goals 0–10),
  renormalized.
- Eligibility: match date ≥ 2013-08-01 (2012/13 is burn-in), both teams have
  ≥ 19 prior matches in the dataset, and the match is Pinnacle-complete.
  Coverage: 4,453 of 5,150 (86.5%).

Prices: Pinnacle early quoted odds (primary, gross), Betfair Exchange early
(secondary, commission-adjusted, 2024/25–2025/26).

## 5. Statistical treatment

**Confidence intervals.** Percentile bootstrap, B = 10,000, seed 42, 95% CIs
on mean close_EV and mean ROI, under three schemes side by side:

1. **iid over bets** — the optimistic baseline. Exception: Baseline 0's three
   selections per match are mechanically correlated (shared booksum, exactly
   one wins), so its scheme-(i) resampling unit is the **match**; treating
   15,450 selections as independent would understate CI width by roughly √3.
2. **Cluster bootstrap over (season, ISO-week) blocks** — resamples whole
   fixture-weeks, capturing same-week correlation.
3. **Leave-one-season-out jackknife** — min/max of the per-season-excluded
   means, plus the per-season means themselves.

Rows with fewer than 30 bets are flagged `INSUFFICIENT_N` and their bootstrap
CIs suppressed (point estimates only) — reported, never silently dropped.

**Required-n heuristic.** For an observed mean edge `e`,
`required_n ≈ (1.4/e)²` independent observations for ~80% power, reported
per baseline and θ with a one-line sufficiency verdict.

**Model diagnostics (Baseline 2).** Multiclass log-loss on all predicted
matches for uniform, the toy model, de-vigged Pinnacle early, and de-vigged
Pinnacle close. Expected ordering `close ≤ early < model < uniform`; the
harness halts if the model "beats" the close (that is lookahead leakage, not
brilliance) or fails to beat uniform (implementation bug).

## 6. Known limitations

1. **The "early" price is a snapshot, not an open.** Per notes.txt, odds are
   collected **Friday** afternoons for weekend fixtures and Tuesday afternoons
   for midweek fixtures — roughly T−1 to T−3 days. The bet-to-close horizon
   cannot be varied in this backtest.
2. **Multiplicative de-vig only.** It does not correct favourite–longshot
   bias; **Shin**'s method is the known improvement and is deliberately out of
   scope for v1.
3. **`Max` prices are often not executable.** Soft books limit winning
   accounts; Baseline 1 replicates a known effect and is an instrument demo,
   not a discovered edge.
4. **The benchmark has no future.** Pinnacle left this dataset on
   **2026-01-17**; a forward-running version must benchmark against the
   exchange close instead.
5. **Correlated observations.** Fixtures within the same week and team-level
   model errors reduce the effective sample size; that is exactly why the
   week-**cluster** bootstrap and per-season tables are reported alongside the
   iid CIs.
6. **Single league, single market.** EPL 1X2 only; results do not generalize
   automatically to other leagues or markets.
7. **Selection effect in Baseline 2.** The ≥ 19-prior-matches eligibility rule
   excludes newly **promoted** teams' early fixtures, so the tested population
   is not all matches.
8. **Commission scenarios.** Betfair standard **commission** is 6%
   (June 2026), Smarkets 2%; both are reported wherever exchange prices are
   used, and raw exchange odds are gross of commission.

## 7. Acceptance gates

Ten gates (G1–G10) cover load integrity, the Pinnacle subset, de-vig sanity,
the Baseline 0 calibration range, model log-loss ordering, a synthetic
future-match no-lookahead test, byte-identical determinism across two full
runs (seeded bootstrap, no wall-clock timestamps in generated output), a green
test suite, documentation completeness, and network isolation (only
`download.py` may import `requests`). `python -m clv.run` prints the full
checklist and halts on any failure.

## 8. Markets extension (v3): Over/Under 2.5 goals and Asian handicap

`python -m clv.markets_hunt` re-runs the full measurement protocol — fresh,
with no reuse of any EPL-1X2 verdict — on the two other Pinnacle markets in
the same files. Results in [MARKETS_EXTENSION.md](MARKETS_EXTENSION.md).

**Data.** Pinnacle O/U 2.5 (`P>2.5/P<2.5`, closing `PC>2.5/PC<2.5`) and
Asian handicap (`AHh/AHCh` lines; `PAHH/PAHA`, closing `PCAHH/PCAHA`) exist
only in the Max/Avg-era files (2019/20 onwards); the earlier files carry
BetBrain aggregates with **no closing prices at all**, so CLV is unmeasurable
before 2019/20. Populations: 2,478 O/U-complete matches (12 sporadic gaps and
the 170-match Pinnacle tail excluded, counts pinned in `clv.verify`) and
2,490 AH-complete matches. Exchange O/U and AH columns exist 2024/25 onwards.

**Two-way de-vig.** `p_i = q_i / (q_x + q_y)`, same booksum guard as 3-way.
For AH the pair prices a market with pushes: a fair price satisfies
`p_win (O − 1) = p_lose`, so `1/O_fair = p_win / (p_win + p_lose)` — an
identity that also holds for quarter lines when the win/lose masses are the
stake-weighted mixtures over the two adjacent half lines. De-vigged AH
probabilities (and therefore AH `close_EV`) are **conditional on the bet
being decided**; unconditional EV has the same sign, scaled by `1 − p_push`.

**Line moves.** The handicap line moves early→close in 949 of 2,490 matches
(38%). A closing price on a moved line is a different bet, so every AH
early-vs-close comparison is restricted to the 1,541 unchanged-line matches;
the exclusion is counted, never silent. The O/U 2.5 line cannot move by
construction.

**Protocol.** Own dev/eval split at **2022-08-01** (the 1X2 split predates
this data): dev = 2019/20–2021/22, eval = 2022/23 onwards, pre-registered
before any evaluation-window number was computed. Same six pure walk-forward
configs as the v2 hunt, market probabilities derived from the identical
11×11 scoreline grid; market-blend grid on the best pure config; selection by
development binary log-loss (AH: half-line matches, where the outcome is
always decided). Value rule, θ grid, commission scenarios, drift probes
(O/U by own-odds band; AH by early-line band — AH prices cluster near evens
by construction), exchange probes, and the four edge-candidate criteria are
all identical to the v2 hunt. Gates MG1–MG6 mirror G1-style load facts,
de-vig sanity, the calibration range [−0.06, −0.005], the leakage tripwire,
the injection test (`tests/test_markets.py`), and double-run determinism.

**Known limitations (markets extension).**

1. **Seven seasons, not fourteen.** ~2,480 (O/U) and 1,541 (AH) matches;
   both windows are short and season-level stability reads are coarser than
   in v1.
2. **The dev window contains 2020/21**, the closed-stadium COVID season —
   hypothesis formation saw an unrepresentative league.
3. **AH `close_EV` is conditional on a decided bet.** Sign is unaffected;
   magnitudes are slightly larger than unconditional EV (÷ (1 − p_push)).
4. **The unchanged-line restriction is a selection effect.** Matches where
   the line moved — i.e. where significant new information arrived — are
   excluded by construction, so AH drift estimates describe the stable-line
   subpopulation only.
5. **The AH half-line ladder population is small** (255 dev / 325 eval;
   157/198 where the close is comparable), and at half lines the line
   absorbs nearly all information, so log-loss comparisons there are noisy —
   the per-window AH tripwire was re-specified to pooled windows for exactly
   this reason (disclosed in the report), and the bit-exact injection test
   remains the primary lookahead gate.
6. **Same snapshot timing as v1.** The "early" price is the Friday/Tuesday
   collection; the bet-to-close horizon cannot be varied.
7. **Exchange legs are two seasons only**, with a handful of illiquid
   quotes excluded by a counted booksum rule — nothing there can exceed
   "suggestive".

## 9. Shin de-vig benchmark (v3)

`python -m clv.shin_compare` re-runs Probe P1 with the de-vigged Pinnacle
close computed by **Shin's method** (the insider-trading formulation) instead
of multiplicative, side by side. Results in [SHIN_P1.md](SHIN_P1.md); the
committed v1/v2 results remain multiplicative everywhere.

**Method.** With inverse quoted odds `q_i = 1/O_i` and booksum `B = Σq`,
Shin probabilities are

```
p_i = [ sqrt(z² + 4 (1 − z) q_i² / B) − z ] / (2 (1 − z))
```

where the insider fraction `z` solves `Σ p_i = 1` (Shin 1993; Jullien &
Salanié 1994 inversion). Solved by fixed-iteration bisection —
deterministic, byte-identical. `z = 0` (fair odds) reduces to raw
probabilities; against multiplicative de-vig, Shin moves the favourite's
probability up and longshots' down (`p(q)` is convex through the origin
with zero slope, so with the sum pinned there is a single crossing).
Verified on all 5,150 closes: `z ∈ [0.0003, 0.0268]`, favourite up and
longshot down on every market (gate SHG2), and the multiplicative arm
reproduces the committed `results/hunt_probes.csv` cell for cell (SHG1).

**Protocol.** Identical population, cells, dev/eval split, hypothesis rule
and edge-candidate criteria as P1; the only change is the transform. The
pre-registered question: does any cell's verdict change?

**Finding: no.** No cell's hypothesis status or verdict differs. Shin moves
the *levels* visibly — the whole-population calibration goes from −0.0237
to −0.0308, and longshot cells become substantially more negative (e.g.
back-A at odds >7: −0.0163 → −0.0859 eval), because Shin says longshot
closing probabilities are lower than multiplicative pretends — but every
cell that was negative stays negative. If anything, Shin says backing
longshots at the early price is *worse* than the v1/v2 tables show. The
favourite–longshot correction is real and visible, and it was not hiding an
exploit: the v1/v2 multiplicative choice did not mask any P1 edge.

**Known limitations (Shin benchmark).**

1. **Shin's z is a model, not an observation.** The insider-trading
   structure is one theory of where the vig sits; the "true" de-vig is
   unidentifiable from prices alone. That is exactly why the comparison is
   reported side by side instead of replacing the benchmark.
2. **1X2 only.** The 2-way markets (O/U, AH) have a degenerate Shin
   solution structure and thin margins; extending Shin there was not run.
3. **close_EV levels under Shin are not comparable to v1/v2 tables** —
   only within-file comparisons are meaningful.

## 10. Continuous drift regression (v3)

`python -m clv.drift_regression` supplements the bucketed Probe P1 with a
regression of `close_EV` on `log(O_taken)` over the same Baseline-0
population and the same 2017-08-01 dev/eval split, with standard errors
clustered on the same (season, ISO-week) blocks as the v2 bootstrap
(Liang–Zeger sandwich, G/(G−1) factor, hand-verified in
`tests/test_stats.py`). Results in
[DRIFT_REGRESSION.md](DRIFT_REGRESSION.md); both probes are kept and
reported together.

**Pre-registered criteria** (fixed before the eval window was fit):
hypothesis iff the dev slope's cluster-robust 95% CI excludes 0;
confirmation requires eval slope of the same sign, eval CI excluding 0,
|slope| ≥ 0.006 per unit log-odds (≈0.5% close_EV across the interquartile
odds span), and n_eval ≥ 2,000. A confirmed slope is evidence of
**structure in the drift, not an edge** — an edge still requires a positive
close_EV region clearing the four v2 criteria.

**Findings.** Under the multiplicative close the pooled dev slope's CI
includes 0 — no hypothesis, agreeing with the bucketed P1 (0 of 15 cells).
Under the Shin close a **negative slope is confirmed** (dev −0.0211, eval
−0.0289, both CIs excluding 0): the longer the odds, the more the early
price loses to the close. This is the favourite–longshot structure the
binned probe could not resolve, visible only under a transform that does
not flatten the margin by construction. The fitted eval lines stay below
zero across the entire observed odds range under both transforms — the
trend relocates the loss, it does not create a winning region.

**Known limitations (drift regression).**

1. **The confirmed trend is transform-dependent.** Under multiplicative
   de-vig the slope is indistinguishable from zero; under Shin it is
   clearly negative. What is identified is the *joint* statement "if Shin
   is the right vig model, longshot early prices are worse than they
   look" — the data cannot separate the drift's shape from the vig model.
2. **Linearity in log-odds is an assumption.** The regression buys power
   by imposing shape; a non-monotone pattern would be better seen by the
   binned probe (which found none).
3. **Pooling selections mixes composition.** Draw odds occupy a narrow
   band, so the pooled slope partly reflects selection mix; per-selection
   slopes are reported alongside as descriptive.
