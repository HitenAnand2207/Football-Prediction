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


def club_names(bootstrap: dict) -> dict[int, str]:
    return {t["id"]: NAMES.get(t["name"], t["name"]) for t in bootstrap["teams"]}


def player_names(bootstrap: dict) -> dict[int, str]:
    return {p["id"]: p["web_name"] for p in bootstrap["elements"]}


def matches(fixtures: list[dict], clubs: dict[int, str], names: dict[int, str]) -> list[dict]:
    """The season's dated matches in kick-off order, with score and scorers once they start.

    `code` is used as the id because the source reuses `id` every season.
    """
    found = []
    for f in fixtures:
        if not f["kickoff_time"]:  # postponed, no new date yet
            continue
        match = {"id": f["code"], "week": f["event"], "kickoff": f["kickoff_time"], "home": clubs[f["team_h"]], "away": clubs[f["team_a"]],
                 "state": "upcoming"}
        if f["started"]:
            stats = {s["identifier"]: s for s in f["stats"]}
            goals, own = stats.get("goals_scored", {}), stats.get("own_goals", {})
            match |= {
                "state": "finished" if f["finished"] or f["finished_provisional"] else "live",
                "minute": f["minutes"], "score": [f["team_h_score"] or 0, f["team_a_score"] or 0],
                # An own goal is listed under the player's club but counts for the other side.
                "scorers": [[{"name": names.get(g["element"], "Unknown"), "goals": g["value"], "own": is_own}
                             for source, is_own in ((goals.get(side, []), False), (own.get(other, []), True)) for g in source]
                            for side, other in (("h", "a"), ("a", "h"))],
            }
        found.append(match)
    return sorted(found, key=lambda m: (m["kickoff"], m["id"]))


def lineup(week: dict, home: str, away: str, players: list[dict]) -> list[list[dict]] | None:
    """Who really started and came on for each side, or None until both elevens are known.

    A club with two matches in the gameweek has its numbers added together, so it is left out.
    """
    stats = {e["id"]: e["stats"] for e in week["elements"] if len(e["explain"]) == 1}
    sides = [[{"id": p["id"], "name": p["name"], "line": p["pos"], "started": s["starts"] > 0, "minutes": s["minutes"],
               "goals": s["goals_scored"], "assists": s["assists"], "own_goals": s["own_goals"],
               "yellows": s["yellow_cards"], "reds": s["red_cards"]}
              for p in players if p["team"] == team and (s := stats.get(p["id"])) and (s["starts"] or s["minutes"])]
             for team in (home, away)]
    if any(sum(p["started"] for p in side) != 11 for side in sides):
        return None
    clock = max(p["minutes"] for side in sides for p in side)
    for side in sides:
        for p in side:
            p["off"] = p["started"] and p["minutes"] < clock
    return sides


def merge(known: list[dict], fresh: list[dict]) -> list[dict]:
    """Update matches by id. The source's caches lag by minutes, so a copy from earlier in a match is ignored."""
    def progress(m: dict) -> tuple[int, int]:
        return ("upcoming", "live", "finished").index(m["state"]), m.get("minute", 0)
    merged = {m["id"]: m for m in known}
    for m in fresh:
        if m["id"] not in merged or progress(m) >= progress(merged[m["id"]]):
            merged[m["id"]] = m
    return sorted(merged.values(), key=lambda m: (m["kickoff"], m["id"]))


def history(summary: dict, clubs: dict[int, str], limit: int = 10) -> list[dict]:
    """A player's latest matches, newest first."""
    return [{"kickoff": m["kickoff_time"], "opponent": clubs[m["opponent_team"]], "at_home": m["was_home"],
             "score": [m["team_h_score"], m["team_a_score"]], "minutes": m["minutes"], "goals": m["goals_scored"],
             "assists": m["assists"], "yellows": m["yellow_cards"], "reds": m["red_cards"], "xg": float(m["expected_goals"])}
            for m in summary["history"][-limit:][::-1] if m["team_h_score"] is not None]


def snapshot(bootstrap: dict, fixtures: list[dict], weeks: dict[int, dict]) -> dict:
    """Reduce the raw responses to what the app needs. `weeks` maps gameweek -> its live data."""
    teams = club_names(bootstrap)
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
            "chance": chance / 100, "news": p["news"], "news_added": p["news_added"], "minutes": p["minutes"], "starts": p["starts"],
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
        "fixtures": matches(fixtures, teams, player_names(bootstrap)),
    }
