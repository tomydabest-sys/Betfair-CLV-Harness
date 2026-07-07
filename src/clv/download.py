"""Download the 14 season CSVs (and notes.txt) from football-data.co.uk.

This is the ONLY module in the package allowed to touch the network.
Files are cached in data/raw/ and never re-downloaded if present unless
``force=True`` (CLI: ``--force-download``).
"""

import time

import requests

from clv import DATA_RAW, SEASONS

URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
NOTES_URL = "https://www.football-data.co.uk/notes.txt"

TIMEOUT = 30
RETRIES = 3


def _fetch(url: str) -> bytes:
    """GET with a 30s timeout and 3 retries with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            response = requests.get(url, timeout=TIMEOUT)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < RETRIES - 1:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"failed to download {url} after {RETRIES} attempts: {last_error}")


def season_path(season: str):
    return DATA_RAW / f"E0_{season}.csv"


def notes_path():
    return DATA_RAW / "notes.txt"


def download_all(force: bool = False) -> None:
    """Fetch every season CSV plus notes.txt into data/raw/, honouring the cache."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        path = season_path(season)
        if path.exists() and not force:
            print(f"  cached  {path.name}")
            continue
        content = _fetch(URL_TEMPLATE.format(season=season))
        path.write_bytes(content)
        print(f"  fetched {path.name} ({len(content):,} bytes)")
    if not notes_path().exists() or force:
        notes_path().write_bytes(_fetch(NOTES_URL))
        print("  fetched notes.txt")
    else:
        print("  cached  notes.txt")


if __name__ == "__main__":
    download_all()
