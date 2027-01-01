"""Load match results from the football-data.co.uk CSVs: data/ is the Premier League, data/laliga/ and so on are the others."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# league -> its code at football-data.co.uk. The Premier League lives in data/ itself, the others in data/<league>/.
DIVISIONS = {"pl": "E0", "laliga": "SP1", "seriea": "I1", "bundesliga": "D1", "ligue1": "F1"}

# Short names in the source that readers wouldn't recognise
NAMES = {
    "Ath Bilbao": "Athletic Bilbao", "Ath Madrid": "Atletico Madrid", "Betis": "Real Betis", "Celta": "Celta Vigo",
    "Espanol": "Espanyol", "La Coruna": "Deportivo", "Santander": "Racing Santander", "Sociedad": "Real Sociedad",
    "Vallecano": "Rayo Vallecano", "Milan": "AC Milan", "Ein Frankfurt": "Eintracht Frankfurt", "FC Koln": "Cologne",
    "M'gladbach": "Gladbach", "Paris SG": "PSG",
}


@dataclass(frozen=True)
class Match:
    id: str
    date: date
    home: str
    away: str
    hg: int
    ag: int
    hst: int  # shots on target
    ast: int
    odds: tuple[float, float, float] | None  # average closing odds, home/draw/away

    @property
    def result(self) -> int:
        """0 = home win, 1 = draw, 2 = away win."""
        return 0 if self.hg > self.ag else 1 if self.hg == self.ag else 2

    @property
    def season(self) -> int:
        """Starting year: a match in May 2025 belongs to season 2024."""
        return self.date.year if self.date.month >= 7 else self.date.year - 1


def _parse_date(text: str) -> date:
    fmt = "%d/%m/%Y" if len(text) == 10 else "%d/%m/%y"
    return datetime.strptime(text, fmt).date()


def parse_csv(text: str) -> list[Match]:
    matches = []
    for row in csv.DictReader(text.splitlines()):
        if not all(row.get(k) for k in ("FTHG", "FTAG", "HST", "AST")):
            continue  # fixture without a result, a blank line, or a match awarded without being finished
        day = _parse_date(row["Date"])
        try:
            odds = tuple(float(row[k]) for k in ("AvgCH", "AvgCD", "AvgCA"))
        except (KeyError, TypeError, ValueError):
            odds = None
        home, away = (NAMES.get(row[k], row[k]) for k in ("HomeTeam", "AwayTeam"))
        key = f"{day:%Y%m%d}-{home}-{away}".replace(" ", "_").replace("'", "")
        matches.append(Match(key, day, home, away, int(row["FTHG"]), int(row["FTAG"]),
                             int(row["HST"]), int(row["AST"]), odds))
    return matches


def load_matches(data_dir: Path = DATA_DIR) -> list[Match]:
    matches = {m.id: m for path in sorted(data_dir.glob("*.csv")) for m in parse_csv(path.read_text(encoding="utf-8-sig"))}
    if not matches:
        raise FileNotFoundError(f"No match CSVs with results found in {data_dir}")
    return sorted(matches.values(), key=lambda m: (m.date, m.id))


def match_dict(m: Match) -> dict:
    """The form stored in artifacts/model.json."""
    return {"id": m.id, "date": m.date.isoformat(), "season": m.season, "home": m.home, "away": m.away,
            "hg": m.hg, "ag": m.ag, "hst": m.hst, "ast": m.ast}
