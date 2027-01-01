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
from backend.league import ARTIFACT, League
from backend.players import WINDOW
from backend.season import projection
from ml.data import DIVISIONS, Match, match_dict, parse_csv
from ml.model import Params, fit

log = logging.getLogger("uvicorn.error")
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
PLAYERS_EVERY, RESULTS_EVERY, SCORES_EVERY = 3600, 6 * 3600, 60
_one_at_a_time = threading.Lock()  # five leagues refitting together would starve a small server


def season_code(day: date) -> str:
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


class Live:
    """The Premier League. backend/espn.py changes where the data comes from."""
    code = "pl"
    name = "Premier League"
    relegated = 3  # clubs that go down
    artifact = ARTIFACT
    snapshot = ARTIFACTS / "players.json"
    has_chances = True  # enough player data to give each one a chance of scoring

    def __init__(self) -> None:
        self.league = League(artifact=self.artifact)
        data = json.loads(self.snapshot.read_text(encoding="utf-8"))
        self.players, self.fixtures, self.updated = data["players"], data["fixtures"], data["updated"]
        self._weeks: dict[int, dict] = {}  # finished gameweeks never change
        self._due = {name: 0.0 for name, _, _ in self.jobs()}
        self._lock = threading.Lock()
        self._names: tuple[dict, dict] | None = None  # club and player names by id, for reading live scores
        self._scores_due = 0.0
        self._scores_lock = threading.Lock()
        self._lineups: dict[int, tuple[float, dict]] = {}  # gameweek -> when it was loaded, and its player data
        self._lineups_lock = threading.Lock()
        self._projection: tuple[League | None, list[dict]] = (None, [])  # the results it was worked out from, and how they could end
        self._projection_lock = threading.Lock()

    def jobs(self):
        return ("results", RESULTS_EVERY, self.load_results), ("players", PLAYERS_EVERY, self.load_players)

    def refresh_soon(self) -> None:
        """Called on requests. Starts at most one background refresh, only when something is due."""
        if time.monotonic() >= min(self._due.values()) and self._lock.acquire(blocking=False):
            threading.Thread(target=self._refresh, daemon=True).start()

    def _refresh(self) -> None:
        try:
            with _one_at_a_time:
                self.projection()  # from the bundled results first, so the home page has something soon after waking up
            for name, every, job in self.jobs():
                if time.monotonic() < self._due[name]:
                    continue
                try:
                    with _one_at_a_time:
                        job()
                    self._due[name] = time.monotonic() + every
                except Exception as error:  # keep serving the last good data
                    log.warning("Could not refresh %s: %s", name, error)
                    self._due[name] = time.monotonic() + 600
            with _one_at_a_time:
                self.projection()
        finally:
            self._lock.release()

    def projection(self) -> list[dict]:
        """How the season could finish. Worked out again only when there are new results."""
        with self._projection_lock:
            league = self.league
            if self._projection[0] is not league:
                self._projection = league, projection(league.model, league.table, league.matches, self.relegated)
            return self._projection[1]

    def weeks_in_play(self) -> set[int]:
        """Gameweeks with a match that should be on now. Gives up after four hours if one is never marked as over."""
        now = datetime.now(timezone.utc)
        since, until = ((now - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ") for h in (4, 0))
        return {f["week"] for f in self.fixtures if since < f["kickoff"] <= until and f["state"] != "finished"}

    def refresh_scores(self) -> None:
        """Called on requests. Waits for new scores, at most once a minute and only during matches."""
        weeks = self.weeks_in_play()
        if not weeks:
            return
        with self._scores_lock:
            if time.monotonic() < self._scores_due:
                return
            try:
                for week in weeks:  # the list for one week is cached for far less time than the full one
                    self.fixtures = fpl.merge(self.fixtures, self.fetch_day(week))
            except Exception as error:  # keep showing the last known score
                log.warning("Could not refresh scores: %s", error)
            self._scores_due = time.monotonic() + SCORES_EVERY

    def fetch_day(self, week) -> list[dict]:
        """The matches in one gameweek, or on one day for the other leagues."""
        if not self._names:
            bootstrap = json.loads(get(f"{fpl.BASE}/bootstrap-static/"))
            self._names = fpl.club_names(bootstrap), fpl.player_names(bootstrap)
        return fpl.matches(json.loads(get(f"{fpl.BASE}/fixtures/?event={week}")), *self._names)

    def lineup(self, home: str, away: str) -> list[list[dict]] | None:
        """The real line-ups for a match that has started. Waits for new data, at most once a minute."""
        match = next((f for f in self.recent_matches() if (f["home"], f["away"]) == (home, away)), None)
        if not match:
            return None
        week = match["week"]
        with self._lineups_lock:
            loaded, data = self._lineups.get(week, (None, {"elements": []}))
            if loaded is None or time.monotonic() - loaded >= SCORES_EVERY:
                try:
                    data = json.loads(get(f"{fpl.BASE}/event/{week}/live/"))
                except Exception as error:  # keep showing the last known line-ups
                    log.warning("Could not refresh line-ups: %s", error)
                self._lineups = {week: (time.monotonic(), data)}
        return fpl.lineup(data, home, away, self.players)

    def recent_matches(self) -> list[dict]:
        """Matches being played now, and those that kicked off in the last 12 hours."""
        since = (datetime.now(timezone.utc) - timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        return [f for f in self.fixtures if f["state"] != "upcoming" and f["kickoff"] > since]

    def load_players(self) -> None:
        bootstrap = json.loads(get(f"{fpl.BASE}/bootstrap-static/"))
        fixtures = json.loads(get(f"{fpl.BASE}/fixtures/"))
        wanted = fpl.finished_gameweeks(bootstrap)[-WINDOW:]
        self._weeks = {w: self._weeks.get(w) or json.loads(get(f"{fpl.BASE}/event/{w}/live/")) for w in wanted}
        data = fpl.snapshot(bootstrap, fixtures, self._weeks)
        listed = {f["id"] for f in data["fixtures"]}  # drops postponed matches and last season's
        self.players, self.fixtures = data["players"], fpl.merge([f for f in self.fixtures if f["id"] in listed], data["fixtures"])
        self._names = fpl.club_names(bootstrap), fpl.player_names(bootstrap)
        self.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def load_results(self) -> None:
        text = get(f"https://football-data.co.uk/mmz4281/{season_code(date.today())}/{DIVISIONS[self.code]}.csv").decode("utf-8-sig")
        fresh = parse_csv(text)
        known = {m["id"]: m for m in self.league.all_matches}
        if all(m.id in known for m in fresh):
            return
        known.update({m.id: match_dict(m) for m in fresh})
        rows = sorted(known.values(), key=lambda m: (m["date"], m["id"]))
        matches = [Match(r["id"], date.fromisoformat(r["date"]), r["home"], r["away"], r["hg"], r["ag"],
                         r["hst"], r["ast"], None) for r in rows]
        model = asdict(fit(matches, matches[-1].date + timedelta(days=1), Params(**self.league.params)))
        self.league = League(matches=rows, model=model, artifact=self.artifact)
