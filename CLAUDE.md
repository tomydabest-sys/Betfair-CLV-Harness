# Standing project rules (read before changing anything)

This repo is a closing-line-value (CLV) measurement harness with an
unusually high statistical-rigor bar. It is a measurement instrument, not a
betting system, and **a null result is a successful outcome**. Every change
must match the rigor bar below exactly. Do not relax it.

## Pre-registration and dev/eval discipline

- Every new probe or model gets its own pre-registered protocol: the
  hypothesis, population, split point, and success criteria are stated
  *before* any eval-window result is looked at (see `clv/hunt.py` for the
  template; the 1X2 split is `DEV_END = 2017-08-01`).
- Hyperparameter and model selection use the development window only.
  Verdicts come only from the frozen evaluation window.
- Never tune bands, thresholds, or criteria after seeing eval results.

## Edge-candidate criteria (fixed)

Nothing is reported as an "edge candidate" unless it clears all four
criteria from `hunt.py::_is_candidate`:

1. eval mean `close_EV > 0`;
2. week-cluster 95% CI lower bound `> 0`;
3. leave-one-season-out minimum `> 0`;
4. `n >= 200`.

Anything less is **"suggestive" at best — say so explicitly, in that word.**

## Data integrity: HALT, don't paper over

- Any new data source or column needs `verify.py`-style fact assertions
  (presence per season, null patterns, expected ranges, booksum sanity via
  the de-vig) that HALT on schema drift, like the existing Phase 0 checks.
- Never silently `fillna`, drop, or work around missing/unexpected data.
  Explicit, counted, reported exclusions are acceptable; silent ones are not.

## No lookahead

- Any walk-forward model needs a future-injection test like
  `tests/test_no_lookahead.py` / `tests/test_models.py::test_no_lookahead`,
  including the placebo (a *past* injection must change the prediction).

## Determinism

- Seeded bootstraps (seed 42, B=10,000), no wall-clock timestamps in any
  generated output, dates come from the data's own range, 4 dp rounding.
- Every generator must produce byte-identical output across two consecutive
  full runs, and must check this itself (double-run hash, like G7/HG4).

## Committed results are immutable

- Never hand-edit or overwrite the committed `RESULTS.md`, `HUNT.md`, or
  `results/*.csv` for the EPL 1X2 work. All new work is additive: new
  files, new gates, new tests. Existing results stay reproducible.

## Gates

- New code gets new entries in the gate-checklist pattern (G1–G10, HG1–HG4,
  MG*, …) rather than skipping gate discipline. A gate failure HALTs the
  run with a precise report; nothing is "fixed" to look right.

## Voice

- Plain, honest, no spin. If something doesn't clear the bar, write
  "no edge found" — not "promising signal that needs more data".
- Report the comparison plainly even when the answer is "nothing changed";
  that is itself a useful finding.

## Quick commands

- `python -m clv.run` — full v1 harness (download, verify, baselines, gates).
- `python -m clv.hunt` — pre-registered edge hunt (v2).
- `pytest` — test suite (needs `data/raw/`; run `python -m clv.download` first).
