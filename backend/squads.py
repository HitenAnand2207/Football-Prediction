"""Combine team and player data into the picks shown for a match."""
from __future__ import annotations

from backend.players import form_trend, likely_eleven, expected_minutes, player_chances, position_rates

POSITIONS = {1: "Goalkeeper", 2: "Defender", 3: "Midfielder", 4: "Forward"}


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _reasons(p: dict) -> dict[str, str]:
    """One factual line per category, from this season's numbers."""
    apps = _count(p["starts"], "start")
    score = f"{_count(p['goals'], 'goal')} from {p['xg']:.1f} expected in {apps}"
    if p["penalties"]:
        score += ", takes penalties"
    slips = [_count(p[k], word) for k, word in (
        ("reds", "red card"), ("own_goals", "own goal"), ("penalties_missed", "missed penalty")) if p[k]]
    slips = [s.replace("penaltys", "penalties") for s in slips]
    return {
        "score": score,
        "assist": f"{_count(p['assists'], 'assist')} from {p['xa']:.1f} expected in {apps}",
        "booked": ", ".join([f"{_count(p['yellows'], 'yellow card')} in {apps}", *slips]),
    }


def squad_view(players: list[dict], team: str, team_goals: float) -> dict:
    league = position_rates(players)
    goals = sum(p["goals"] for p in players) or 1
    assists_per_goal = sum(p["assists"] for p in players) / goals
    everyone = [{**p, "expected_minutes": expected_minutes(p["recent"], p["chance"])} for p in players if p["team"] == team]
    squad = [p for p in everyone if p["chance"] > 0]
    eleven = {p["id"] for p in likely_eleven(squad)}
    view = [
        {"id": p["id"], "name": p["name"], "position": POSITIONS[p["pos"]], "line": p["pos"], "likely_starter": p["id"] in eleven,
         "expected_minutes": round(p["expected_minutes"]), "available": p["chance"], "fitness": p["news"],
         "form": form_trend(p), "recent_goals": p["recent_goals"], "recent_assists": p["recent_assists"],
         "chances": {k: round(v, 4) for k, v in chances.items()}, "reasons": _reasons(p)}
        for p, chances in zip(squad, player_chances(squad, team_goals, league, assists_per_goal))
    ]
    missing = [{"name": p["name"], "fitness": p["news"] or "Unavailable"}
               for p in sorted(everyone, key=lambda p: -p["minutes"]) if p["chance"] == 0 and p["minutes"] >= 180]
    return {"players": sorted(view, key=lambda p: -p["chances"]["score"]), "missing": missing}
