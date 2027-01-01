"""Download seasons from football-data.co.uk into data/.

    python -m ml.fetch 2526 2627     # Premier League, then: python -m ml.train
    python -m ml.fetch laliga 2627   # another league, then: python -m ml.train laliga

The leagues are laliga, seriea, bundesliga and ligue1.
"""
import re
import sys
import urllib.request

from ml.data import DATA_DIR, DIVISIONS


def main(seasons: list[str]) -> None:
    league = seasons.pop(0) if seasons and seasons[0] in DIVISIONS else "pl"
    division, folder = DIVISIONS[league], DATA_DIR if league == "pl" else DATA_DIR / league
    folder.mkdir(exist_ok=True)
    if not seasons or not all(re.fullmatch(r"\d{4}", s) for s in seasons):
        raise SystemExit("Give seasons as four digits, for example 2526 for 2025/26.")
    for season in seasons:
        url = f"https://football-data.co.uk/mmz4281/{season}/{division}.csv"
        request = urllib.request.Request(url, headers={"User-Agent": "football-prediction"})
        with urllib.request.urlopen(request, timeout=30) as response:
            content = response.read()
        if b"HomeTeam" not in content[:500]:
            raise SystemExit(f"{url} did not return match data. Nothing was saved for {season}.")
        # The first season in the project is stored as matches.csv
        path = folder / ("matches.csv" if season == "2425" and league == "pl" else f"{division}-{season}.csv")
        path.write_bytes(content)
        print(f"Saved {path.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main(sys.argv[1:])
