# Proposals: candidate extensions, ranked (v3, Phase 2)

**Nothing in this file has been executed.** These are hypotheses awaiting
their own pre-registration and their own dev/eval protocol. Each entry
states the hypothesis, the concrete argument for why it might contain
information the Pinnacle price does not already carry, the cost, and the
pre-registered criteria it would need — written before any of its data has
been looked at. The list is ranked by **plausible non-priced-information
content**, not by novelty or ease. Where the honest answer is "this
probably won't beat what has already been ruled out," it says so.

Context the ranking respects: the v2/v3 hunts have conclusively shown that
goals- and shots-on-target-derived features carry zero information beyond
the Pinnacle price in this league (every blend search ends at or returns to
the pure market on the frozen eval window), that the drift structure is
margin-shaped rather than exploitable, and that vig-free exchange prices
beat a T−1/T−3 book snapshot only gross of commission. Proposals that
re-enter that feature family are excluded outright (see bottom).

---

## 1. Betfair Exchange historical stream (tick-level price paths)

**Hypothesis.** Order-flow and price-path features observable on the
exchange *before* a price move completes (momentum after large
consumption of one side of the book, steam moves propagating from Asian
books, overreaction-and-reversion around team-news release) predict the
remaining drift to the close better than the current two-snapshot
(early, close) view — i.e., there exist entry moments where the
then-available exchange price beats the eventual close net of 2%
commission.

**Why it might contain non-priced information.** This is the only proposal
that is *structurally* outside what a closing price can already embed: the
close is the endpoint of the path, and the hypothesis is about
transiently mispriced moments *along* the path. Market-microstructure
effects of this kind are documented in liquid financial markets and cannot
be tested at all with the current dataset (one Friday snapshot + close).
It also directly addresses limitation 1 (the frozen bet-to-close horizon)
and limitation 4 (Pinnacle's exit makes the exchange the only
forward-running benchmark).

**What it would require.** Betfair's historical stream data (self-recorded
or purchased), a tick loader with its own verify-style facts (market
definitions, suspension gaps, in-play flags — pre-off only), an
event-time alignment layer, and storage well beyond 2 MB of CSVs.
**Cost: expensive — a separate project, not a quick add.**

**Pre-registered criteria (template, fixed before looking).** Dev/eval
split by season on whatever window the data covers, at least one full
season in eval and never touched during feature design; benchmark = the
exchange close (Pinnacle is gone from this data going forward), all
figures net of 2% and 6% commission; edge candidate = the existing four
criteria (eval mean close_EV > 0, week-cluster 95% CI lower bound > 0,
LOSO — or leave-one-month-out if a single season — minimum > 0, n ≥ 200
*independent entry signals*, not ticks); mandatory latency haircut
(execute at the price k ticks after the signal, k pre-registered) and a
no-lookahead gate on the feature windows.

---

## 2. Other leagues on the same provider (Championship, League One/Two, second-tier European)

**Hypothesis.** The Pinnacle early→close drift structure in
lower-attention leagues differs from the EPL's: specifically, P1-style
cells or the continuous drift regression identify an odds region where the
early Pinnacle price *beats* its own close (positive close_EV), because
sharp capital arrives later and corrects more per unit of time in leagues
where limits are lower and modeling attention is thinner.

**Why it might contain non-priced information.** This is not a new
feature — it is the same instrument pointed at a market where the
efficient-close assumption is weakest. The concrete argument: sharp-money
attention is allocated roughly by liquidity, so the EPL close is the
best-defended price in football; E1–E3 and smaller European top flights
have the same data schema but a fraction of the limits. The hunt's null is
an EPL result; limitation 6 says exactly this. The instrument, loader,
gates and tests transfer nearly verbatim (same `football-data.co.uk`
files: `E1.csv`, `E2.csv`, …), which also makes this the cheapest way to
learn whether the whole approach has any purchase anywhere.

**Honest caveat.** The model-ladder half will very likely reproduce the
EPL null (the same public features are just as public in the
Championship). The live question is only the *structural* half — drift
probes and exchange probes. Pinnacle margins are also wider in these
leagues (~4–6%), which mechanically deepens the calibration hole the
probes must climb out of; expect "no edge" to remain the most likely
verdict.

**What it would require.** A league parameter in the loader + download
(new URL pattern, new hard-coded season lists), per-league verify facts
(row counts differ: 552/46-team seasons in E1–E3, promotion/relegation
churn means more distinct team names), and a per-league re-run of the
full protocol. **Cost: cheap** (days, not weeks).

**Pre-registered criteria (template).** Per league, independently: same
dev/eval split logic (DEV_END chosen so eval holds ≥ 40% of
Pinnacle-complete matches; 2017-08-01 works if the columns exist that far
back — verify first, HALT if not); identical four edge-candidate criteria;
identical hypothesis rule for probe cells (dev mean > 0, n_dev ≥ 100);
one league = one family, so report all leagues run, not just interesting
ones (no league-shopping).

---

## 3. Expected goals (xG) from Understat/FBref

**Hypothesis.** A walk-forward team-strength model built on xG (chance
quality) instead of goals/SoT (chance count/outcome) selects a blend
weight λ < 1 against the de-vigged Pinnacle early price on the dev window
*and holds it on eval* — i.e., xG contains information about team strength
that the price does not fully embed at the early timestamp.

**Why it might contain non-priced information.** Within model-feature
space this is the only candidate with a structural argument rather than
"more of the same": goals are a ~0/1/2 sample from a latent scoring
process per match, SoT counts shots without quality, while xG measures the
latent process directly — it is the lowest-variance public estimator of
the thing the Poisson model actually needs. It is the strongest available
test of whether *any* public pre-match feature family can add to the
price.

**Honest caveat — ranked below the two above deliberately.** xG has been
public and free since ~2016 and Pinnacle demonstrably consumes it; the
prior from the v2/v3 blend results (λ → 1 on eval, three markets in a
row) is that this too ends at the pure market. The realistic best outcome
is a better *pure* model (lower standalone log-loss), which is an
instrument improvement, not an edge. This proposal is worth running
mainly because it is the definitive version of the model-ladder null: if
xG doesn't move λ off 1, no public pre-match feature plausibly will.

**What it would require.** A scraper/downloader for a second source (rate
limits, terms of use), team-name reconciliation across sources (the
classic failure mode — needs its own verified mapping table with HALT on
unmatched names), season coverage checks (xG exists from 2014/15 on
Understat), and a new alpha-style feature axis in the ladder. **Cost:
expensive** (the reconciliation and verification work dominates).

**Pre-registered criteria (template).** Same DEV_END = 2017-08-01 (xG
coverage permitting; verify, else shift and say so before running);
selection by dev log-loss only; the *only* pre-registered success signal
for the feature is blend λ < 1 selected on dev **and** blended eval
log-loss < pure-market eval log-loss; any CLV verdict then needs the same
four criteria at Pinnacle early prices. Leakage tripwire: xG model must
not beat the de-vigged close in log-loss on either window; injection test
extended to xG rows.

---

## 4. Cross-market internal consistency at the same book (1X2 × O/U × AH)

**Hypothesis.** The three Pinnacle markets now loaded (1X2, O/U 2.5, AH)
imply, per match, a joint (goal expectation, supremacy) surface; matches
where the three early prices are mutually *inconsistent* identify which
individual price is stale, and backing the stale side beats the close of
that market.

**Why it might contain non-priced information.** It uses no outside data
at all — the "information" is the book's own internal disagreement, which
is a genuinely different object from any team-strength feature and can
exist even when every individual market is efficient against outsiders
(prices update asynchronously). The v3 loader already carries everything
needed, so the marginal cost is analysis code only.

**Honest caveat.** Pinnacle's markets are priced off a shared model and
re-synced frequently; residual inconsistencies are likely inside the
combined margins (~2–3% per market) most of the time. Expect few
qualifying matches — the n ≥ 200 criterion may simply never be met, which
would itself be the finding. **Cost: cheap.**

**Pre-registered criteria (template).** Consistency metric fixed a priori
(e.g. independent-Poisson fit of (μ, supremacy) to O/U+AH, compare implied
1X2 to quoted 1X2); "inconsistent" threshold set on dev only; dev/eval
split at 2022-08-01 (the O/U-AH columns only exist from 2019/20); the
four criteria unchanged; explicit multiple-comparison accounting (three
markets × two directions = six cells, all reported).

---

## 5. A different model class on existing features (Dixon-Coles, Elo)

**Hypothesis.** The independent-Poisson grid misprices specific score
regions (DC: low-scoring draw dependence; Elo: faster strength updates
after shocks), and a class change — not a feature change — moves the
blend weight off λ = 1.

**Why it might contain non-priced information — barely.** The only honest
argument is that the current *class* fails in a correlated way that the
blend can't repair (the λ grid can only mix, not fix, a shape error, e.g.
systematic draw underpricing). DC's correlation correction is a real,
documented deficiency of the current grid.

**Honest assessment: unlikely to beat what has already been ruled out.**
Bookmakers have used bivariate-Poisson-family models for decades; the
information DC adds is thoroughly public. Elo on match results uses
strictly *less* information than the current goals model and is included
here only to be explicitly argued against: it should not be run. DC is
worth having as an instrument refinement (a better pure model sharpens
every future test) — but as an edge hypothesis it is the weakest on this
list. **Cost: cheap–moderate** (DC fitting is fiddly but well documented).

**Pre-registered criteria (template).** Identical to the v2 hunt: DC
enters the existing PURE_GRID as one more config, same DEV_END, same
selection by dev log-loss, same tripwires, same four criteria for any CLV
claim. Success signal for the class (not edge): dev-selected λ < 1 that
survives eval, as in proposal 3.

---

## Considered and excluded

- **More goals/shots feature elaborations (form windows, home/away splits,
  rest days, congestion…):** excluded. The blend search ending at the pure
  market is exactly the statement that this family is priced; the v3
  markets extension reproduced the same null twice more. Adding members to
  a family whose span is already rejected is p-hacking with extra steps.
- **Correct score / BTTS markets:** excluded for a verifiable reason — the
  E0 files carry no such odds columns (checked across all 14 seasons), so
  there is no closing benchmark to measure against on this data source.
- **Team news / lineups:** the information is real and demonstrably moves
  prices, but it arrives *between* this dataset's early snapshot and the
  close — exploiting it is a latency race at lineup release, unobservable
  in any two-snapshot backtest. It belongs inside proposal 1, not as a
  standalone item.
- **Staking schemes (Kelly variants, drift-fading):** not information.
  Nothing in v1–v3 produced a positive-EV region to stake; the Shin-close
  drift trend confirmed in v3 is negative everywhere and therefore
  contains nothing to bet on.
- **Betting the close itself (CLV harvesting via limit orders on the
  exchange):** a market-making strategy whose edge is the commission/queue
  structure, not outcome information — out of scope for a CLV measurement
  harness.

## Ground rules for whichever proposal runs next

Whatever is attempted first, the existing discipline applies unchanged:
protocol and thresholds written down before data is downloaded; dev/eval
split frozen; verify-style facts with HALT on drift for every new column;
injection tests for every walk-forward component; seeded, byte-identical
double runs; verdicts only from the frozen eval window; and "no edge
found" reported in those words when that is what happens.
