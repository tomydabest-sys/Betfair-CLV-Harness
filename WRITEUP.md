# I built a closing-line-value harness for EPL odds. It found nothing — which is the point.

I wanted to know what it would actually take to prove a betting edge, so I
built a measurement instrument rather than a betting system: a closing-line-
value (CLV) harness over 14 seasons of English Premier League 1X2 odds from
football-data.co.uk — 5,320 matches, 5,150 with complete Pinnacle prices. The
idea: if your bets consistently beat the de-vigged Pinnacle closing line, you
probably have an edge; if they don't, you almost certainly don't, whatever
your recent P&L says.

The instrument calibrates cleanly. Backing every selection at Pinnacle's
early price loses 2.4% to Pinnacle's own close — the expected margin-plus-
drift. Using Pinnacle's early line as a "model" against the best price at
soft bookmakers shows +5 to +13% CLV — a well-known effect (soft books lag
the sharp book), useful only as proof the harness can detect real signal,
and largely unbettable anyway since soft books limit winners.

Then the real test: a deliberately simple walk-forward Poisson goals model —
recency-weighted team strengths, shrinkage, no lookahead (enforced by a test
that injects a fake future 30-0 result and demands bit-identical
predictions). Verdict: **no edge**. Its picks lose about 2.2% to the close
across ~3,700 bets and beat the closing price only 47.5% of the time. On the
two seasons of Betfair Exchange prices, its gross CLV is statistically zero
and goes negative at 6% commission.

Caveats, briefly: the "early" price is a Friday-ish snapshot, not a true
open; multiplicative de-vig doesn't correct favourite–longshot bias; fixtures
within a week are correlated, so I report cluster bootstraps and per-season
tables; one league, one market; and Pinnacle left the dataset in January
2026, so a forward version must benchmark against the exchange close.

A null result from an honest instrument beats a positive result from a leaky
one. The harness, gates and full tables are in the repo.
