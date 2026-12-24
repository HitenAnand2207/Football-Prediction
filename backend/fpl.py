"""Player and fixture data from the public Fantasy Premier League API."""
from __future__ import annotations

from backend.players import WINDOW

BASE = "https://fantasy.premierleague.com/api"
# FPL name -> football-data.co.uk name, where they differ
NAMES = {
    "Man Utd": "Man United", "Spurs": "Tottenham", "Coventry City": "Coventry", "Hull City": "Hull",
    "Ipswich Town": "Ipswich", "Leeds United": "Leeds", "Leicester City": "Leicester", "Norwich City": "Norwich",
    "Sheffield Utd": "Sheffield United", "Stoke City": "Stoke", "Swansea City": "Swansea",
}


def finished_gameweeks(bootstrap: dict) -> list[int]:
    return [e["id"] for e in bootstrap["events"] if e["finished"]]


def snapshot(bootstrap: dict, fixtures: list[dict], weeks: dict[int, dict]) -> dict:
    """Reduce the raw responses to what the app needs. `weeks` maps gameweek -> its live data."""
    teams = {t["id"]: NAMES.get(t["name"], t["name"]) for t in bootstrap["teams"]}
    recent: dict[int, list[dict]] = {}
    for week in sorted(weeks)[-WINDOW:]:
        for e in weeks[week]["elements"]:
            recent.setdefault(e["id"], []).append(e["stats"])

    players = []
    for p in bootstrap["elements"]:
        if p["status"] == "u":  # left the club
            continue
        chance = p["chance_of_playing_next_round"]
        if chance is None:
            chance = 100 if p["status"] == "a" else 0
        last = recent.get(p["id"], [])
        players.append({
            "id": p["id"], "name": p["web_name"], "team": teams[p["team"]], "pos": p["element_type"],
            "chance": chance / 100, "news": p["news"], "minutes": p["minutes"], "starts": p["starts"],
            "goals": p["goals_scored"], "assists": p["assists"], "yellows": p["yellow_cards"],
            "reds": p["red_cards"], "own_goals": p["own_goals"], "penalties_missed": p["penalties_missed"],
            "xg": float(p["expected_goals"]), "xa": float(p["expected_assists"]),
            "penalties": p["penalties_order"] == 1,
            "recent": [s["minutes"] for s in last], "recent_minutes": sum(s["minutes"] for s in last),
            "recent_goals": sum(s["goals_scored"] for s in last), "recent_assists": sum(s["assists"] for s in last),
            "recent_xg": sum(float(s["expected_goals"]) for s in last),
            "recent_xa": sum(float(s["expected_assists"]) for s in last),
        })
    return {
        "players": players,
        "fixtures": [
            {"kickoff": f["kickoff_time"], "home": teams[f["team_h"]], "away": teams[f["team_a"]]}
            for f in sorted((f for f in fixtures if f["kickoff_time"] and not f["started"]), key=lambda f: f["kickoff_time"])
        ][:40],
    }
