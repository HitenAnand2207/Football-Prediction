"""Player chances: share out a team's expected goals by who tends to create and take them.

Pure functions, used by the API and by ml/backtest_players.py.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

GK, DEF, MID, FWD = 1, 2, 3, 4
WINDOW = 6            # recent gameweeks used for expected minutes and form
SHRINK = 4            # matches' worth of position average mixed into each player's goal and assist rate
CARD_SHRINK = 15      # cards are rarer and noisier, so they need more


def position_rates(players: Iterable[dict]) -> dict[int, dict[str, float]]:
    """League-wide rates per 90 minutes. Each player has pos, minutes, xg, xa, yellows."""
    total = {p: {"xg": 0.0, "xa": 0.0, "yellows": 0.0, "nineties": 1e-9} for p in (GK, DEF, MID, FWD)}
    for player in players:
        row = total[player["pos"]]
        row["nineties"] += player["minutes"] / 90
        for key in ("xg", "xa", "yellows"):
            row[key] += player[key]
    return {p: {k: r[k] / r["nineties"] for k in ("xg", "xa", "yellows")} for p, r in total.items()}


def expected_minutes(recent: list[int], chance: float = 1.0) -> float:
    """Average minutes over recent gameweeks, pulled slightly towards a short substitute appearance."""
    return chance * (sum(recent) + 30) / (len(recent) + 1) if recent else chance * 15


def player_chances(squad: list[dict], team_goals: float, league: dict, assists_per_goal: float) -> list[dict]:
    """Chance of scoring, assisting and being booked for each player.

    Each needs pos, minutes, xg, xa, yellows and expected_minutes.
    """
    rates = []
    for p in squad:
        nineties, average = p["minutes"] / 90, league[p["pos"]]
        rate = {k: (p[k] + SHRINK * average[k]) / (nineties + SHRINK) for k in ("xg", "xa")}
        rate["yellows"] = (p["yellows"] + CARD_SHRINK * average["yellows"]) / (nineties + CARD_SHRINK)
        rates.append({k: v * p["expected_minutes"] / 90 for k, v in rate.items()})
    xg = sum(r["xg"] for r in rates) or 1
    xa = sum(r["xa"] for r in rates) or 1
    return [
        {"score": 1 - math.exp(-team_goals * r["xg"] / xg),
         "assist": 1 - math.exp(-team_goals * assists_per_goal * r["xa"] / xa),
         "booked": 1 - math.exp(-r["yellows"])}
        for r in rates
    ]


def likely_eleven(squad: list[dict]) -> list[dict]:
    """The eleven with most expected minutes that form a legal shape."""
    ranked = sorted(squad, key=lambda p: -p["expected_minutes"])
    chosen: list[dict] = []
    for pos, minimum in ((GK, 1), (DEF, 3), (MID, 2), (FWD, 1)):
        chosen += [p for p in ranked if p["pos"] == pos][:minimum]
    limits = {GK: 1, DEF: 5, MID: 5, FWD: 3}
    for p in ranked:
        if len(chosen) >= 11:
            break
        if p not in chosen and sum(c["pos"] == p["pos"] for c in chosen) < limits[p["pos"]]:
            chosen.append(p)
    return sorted(chosen, key=lambda p: p["pos"])


def form_trend(player: dict) -> str:
    """Compare recent attacking output with the season as a whole. Describes, does not predict."""
    if player["recent_minutes"] < 180 or player["minutes"] < 450:
        return "unknown"
    season = (player["xg"] + player["xa"]) / player["minutes"] * 90
    recent = (player["recent_xg"] + player["recent_xa"]) / player["recent_minutes"] * 90
    if recent - season > 0.1 and recent > 1.25 * season:
        return "rising"
    if season - recent > 0.1 and recent < 0.75 * season:
        return "falling"
    return "steady"
