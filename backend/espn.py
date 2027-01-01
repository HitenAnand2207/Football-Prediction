"""Every league except the Premier League: fixtures, scores and squad statistics from ESPN's public JSON.

Nobody publishes free expected goals or minutes for these leagues, so players get statistics here but no chances.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from backend import fpl
from backend.http import get
from backend.live import ARTIFACTS, RESULTS_EVERY, Live

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
# ESPN name -> the name used in our results, where they differ
NAMES = {"Alavés": "Alaves", "Athletic Club": "Athletic Bilbao", "Atlético Madrid": "Atletico Madrid", "Málaga": "Malaga",
         "AS Roma": "Roma", "Internazionale": "Inter",
         "1. FC Union Berlin": "Union Berlin", "Bayer Leverkusen": "Leverkusen", "Borussia Dortmund": "Dortmund",
         "Borussia Mönchengladbach": "Gladbach", "FC Augsburg": "Augsburg", "FC Cologne": "Cologne", "Hamburg SV": "Hamburg",
         "SC Freiburg": "Freiburg", "SC Paderborn 07": "Paderborn", "SV Elversberg": "Elversberg", "TSG Hoffenheim": "Hoffenheim",
         "VfB Stuttgart": "Stuttgart",
         "AJ Auxerre": "Auxerre", "AS Monaco": "Monaco", "Le Havre AC": "Le Havre", "Paris Saint-Germain": "PSG", "Stade Rennais": "Rennes"}
STATES = {"pre": "upcoming", "in": "live", "post": "finished"}
LINES = {"G": 1, "D": 2, "M": 3, "F": 4}


def club(team: dict) -> str:
    return NAMES.get(team["displayName"], team["displayName"])


def matches(events: list[dict]) -> list[dict]:
    """The same shape as fpl.matches. `week` is the day, which is what live scores are requested by."""
    found = []
    for e in events:
        status, game = e["status"], e["competitions"][0]
        state = STATES[status["type"]["state"]]
        if state == "finished" and not status["type"]["completed"]:
            continue  # postponed or abandoned
        sides = {c["homeAway"]: c for c in game["competitors"]}
        match = {"id": int(e["id"]), "week": e["date"][:10].replace("-", ""), "kickoff": e["date"][:16] + ":00Z",
                 "home": club(sides["home"]["team"]), "away": club(sides["away"]["team"]), "state": state}
        if state != "upcoming":
            scorers: list[list[dict]] = [[], []]
            for d in game.get("details", []):
                if not d.get("scoringPlay") or d.get("shootout"):
                    continue
                side = scorers[d["team"]["id"] != sides["home"]["team"]["id"]]  # an own goal is listed under the side it counts for
                name = d["athletesInvolved"][0]["shortName"] if d.get("athletesInvolved") else "Unknown"
                known = next((s for s in side if (s["name"], s["own"]) == (name, d["ownGoal"])), None)
                if known:
                    known["goals"] += 1
                else:
                    side.append({"name": name, "goals": 1, "own": d["ownGoal"]})
            match |= {"minute": int(status["clock"] // 60), "scorers": scorers,
                      "score": [int(sides[s]["score"]) for s in ("home", "away")]}
        found.append(match)
    return found


def squad(roster: dict) -> list[dict]:
    players = []
    for a in roster["athletes"]:
        categories = a.get("statistics", {}).get("splits", {}).get("categories", [])
        stats = {s["name"]: int(s["value"]) for c in categories for s in c["stats"]}
        if not stats.get("appearances") or a["position"]["abbreviation"] not in LINES:
            continue
        players.append({
            "id": int(a["id"]), "name": a["displayName"], "team": club(roster["team"]), "pos": LINES[a["position"]["abbreviation"]],
            "appearances": stats["appearances"], "goals": stats["totalGoals"], "assists": stats["goalAssists"],
            "yellows": stats["yellowCards"], "reds": stats["redCards"],
        })
    return players


class Espn(Live):
    has_chances = False

    def __init__(self, code: str, name: str, feed: str, relegated: int = 3) -> None:
        self.code, self.name, self.base, self.relegated = code, name, f"{BASE}/{feed}", relegated
        self.artifact, self.snapshot = ARTIFACTS / f"{code}.json", ARTIFACTS / f"{code}-players.json"
        super().__init__()

    def jobs(self):
        return (*super().jobs(), ("squads", RESULTS_EVERY, self.load_squads))

    def fetch_day(self, day: str) -> list[dict]:
        return matches(json.loads(get(f"{self.base}/scoreboard?dates={day}"))["events"])

    def load_players(self) -> None:
        """Fixtures and results for last month, this month and next."""
        first = datetime.now(timezone.utc).replace(day=1)
        months = [first - timedelta(days=1), first, first + timedelta(days=32)]
        fresh = [m for month in months for m in self.fetch_day(f"{month:%Y%m}")]
        listed = {m["id"] for m in fresh}
        self.fixtures = fpl.merge([f for f in self.fixtures if f["id"] in listed], fresh)

    def load_squads(self) -> None:
        teams = json.loads(get(f"{self.base}/teams"))["sports"][0]["leagues"][0]["teams"]
        with ThreadPoolExecutor(4) as pool:
            rosters = pool.map(lambda t: json.loads(get(f"{self.base}/teams/{t['team']['id']}/roster")), teams)
            self.players = [p for r in rosters for p in squad(r)]
        self.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def lineup(self, home: str, away: str) -> None:
        return None


def others() -> list[Espn]:
    """Germany and France send two clubs down directly. Their third-from-last plays off, which isn't counted."""
    return [Espn("laliga", "La Liga", "esp.1"), Espn("seriea", "Serie A", "ita.1"),
            Espn("bundesliga", "Bundesliga", "ger.1", relegated=2), Espn("ligue1", "Ligue 1", "fra.1", relegated=2)]
