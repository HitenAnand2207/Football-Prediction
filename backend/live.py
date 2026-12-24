"""Keep results, ratings, players and fixtures fresh without redeploying.

The app starts from the files in artifacts/ and then refreshes in the background.
If a source is down, the last good data stays in use.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from backend import fpl
from backend.http import get
from backend.league import League
from backend.players import WINDOW
from ml.data import Match, match_dict, parse_csv
from ml.model import Params, fit

log = logging.getLogger("uvicorn.error")
SNAPSHOT = Path(__file__).resolve().parent.parent / "artifacts" / "players.json"
PLAYERS_EVERY, RESULTS_EVERY = 3600, 6 * 3600


def season_code(day: date) -> str:
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


class Live:
    def __init__(self) -> None:
        self.league = League()
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        self.players, self.fixtures, self.updated = data["players"], data["fixtures"], data["updated"]
        self._weeks: dict[int, dict] = {}  # finished gameweeks never change
        self._due = {"players": 0.0, "results": 0.0}
        self._lock = threading.Lock()

    def refresh_soon(self) -> None:
        """Called on requests. Starts at most one background refresh, only when something is due."""
        if time.monotonic() >= min(self._due.values()) and self._lock.acquire(blocking=False):
            threading.Thread(target=self._refresh, daemon=True).start()

    def _refresh(self) -> None:
        try:
            for name, every, job in (("results", RESULTS_EVERY, self.load_results), ("players", PLAYERS_EVERY, self.load_players)):
                if time.monotonic() < self._due[name]:
                    continue
                try:
                    job()
                    self._due[name] = time.monotonic() + every
                except Exception as error:  # keep serving the last good data
                    log.warning("Could not refresh %s: %s", name, error)
                    self._due[name] = time.monotonic() + 600
        finally:
            self._lock.release()

    def load_players(self) -> None:
        bootstrap = json.loads(get(f"{fpl.BASE}/bootstrap-static/"))
        fixtures = json.loads(get(f"{fpl.BASE}/fixtures/"))
        wanted = fpl.finished_gameweeks(bootstrap)[-WINDOW:]
        self._weeks = {w: self._weeks.get(w) or json.loads(get(f"{fpl.BASE}/event/{w}/live/")) for w in wanted}
        data = fpl.snapshot(bootstrap, fixtures, self._weeks)
        self.players, self.fixtures = data["players"], data["fixtures"]
        self.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def load_results(self) -> None:
        text = get(f"https://football-data.co.uk/mmz4281/{season_code(date.today())}/E0.csv").decode("utf-8-sig")
        fresh = parse_csv(text)
        known = {m["id"]: m for m in self.league.all_matches}
        if all(m.id in known for m in fresh):
            return
        known.update({m.id: match_dict(m) for m in fresh})
        rows = sorted(known.values(), key=lambda m: (m["date"], m["id"]))
        matches = [Match(r["id"], date.fromisoformat(r["date"]), r["home"], r["away"], r["hg"], r["ag"],
                         r["hst"], r["ast"], None) for r in rows]
        model = asdict(fit(matches, matches[-1].date + timedelta(days=1), Params(**self.league.params)))
        self.league = League(matches=rows, model=model)
