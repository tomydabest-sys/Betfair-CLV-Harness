"""CLV measurement harness for English Premier League match odds (1X2).

A measurement instrument, not a betting system: it identifies which
selections a model would have taken at an early price and measures whether
those taken prices beat the de-vigged Pinnacle closing line.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

# The 14 seasons in scope. Fixed list -- do NOT auto-discover newer seasons.
SEASONS = [
    "1213", "1314", "1415", "1516", "1617", "1718", "1819",
    "1920", "2021", "2122", "2223", "2324", "2425", "2526",
]

# Bootstrap settings (deterministic).
SEED = 42
N_BOOTSTRAP = 10_000

# Value-rule thresholds.
THETAS = [0.02, 0.05, 0.10]

# Exchange commission scenarios: Smarkets 2%, Betfair standard 6% (post-June-2026).
COMMISSIONS = [0.02, 0.06]
