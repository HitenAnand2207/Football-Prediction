"""Guess the score of matches still to come: 3 points for the exact score, 1 for the right result."""
from __future__ import annotations

import threading
import time
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.accounts import database, now, signed_in, stamp
from backend.leagues import LEAGUES, LeagueCode, league_of_match

router = APIRouter(prefix="/api")
SHOWN = 50
_settling = threading.Lock()
_settled = float("-inf")


class Pick(BaseModel):
    home: str = Field(max_length=40)
    away: str = Field(max_length=40)
    score: tuple[int, int]


def points(pick: tuple[int, int], score: tuple[int, int]) -> int:
    def side(s):
        return (s[0] > s[1]) - (s[0] < s[1])
    return 3 if tuple(pick) == tuple(score) else int(side(pick) == side(score))


def season_of(kickoff: str) -> int:
    start = datetime.fromisoformat(kickoff)
    return start.year if start.month >= 7 else start.year - 1


def results(live) -> dict[tuple[int, str, str], tuple[int, int]]:
    """Every finished match. The fixture list knows a score hours before the results file does."""
    found = {(m["season"], m["home"], m["away"]): (m["hg"], m["ag"]) for m in live.league.all_matches}
    return found | {(season_of(f["kickoff"]), f["home"], f["away"]): tuple(f["score"]) for f in live.fixtures if f["state"] == "finished"}


@router.get("/results")
def season_results(league: LeagueCode = "pl"):
    """This season's scores, for marking a guest's picks in their own browser."""
    live = LEAGUES[league]
    return [{"season": s, "home": h, "away": a, "score": score} for (s, h, a), score in results(live).items() if s == live.league.season]


def settle() -> None:
    """Give out points for matches that have finished. Runs at most once a minute."""
    global _settled
    with _settling:
        if time.monotonic() - _settled < 60:
            return
        with database() as run:
            waiting = run("SELECT DISTINCT league, season, home, away FROM picks WHERE points IS NULL AND kickoff < ?", stamp(now()))
            known = {code: results(LEAGUES[code]) for code in {w[0] for w in waiting} if code in LEAGUES}
            for league, *match in waiting:
                score = known.get(league, {}).get(tuple(match))
                if not score:
                    continue
                for pick in run("SELECT DISTINCT pick_home, pick_away, model_home, model_away FROM picks "
                                "WHERE season = ? AND home = ? AND away = ? AND points IS NULL", *match):
                    run("UPDATE picks SET score_home = ?, score_away = ?, points = ?, model_points = ? WHERE season = ? AND home = ? "
                        "AND away = ? AND pick_home = ? AND pick_away = ? AND model_home = ? AND model_away = ?",
                        *score, points(pick[:2], score), points(pick[2:], score), *match, *pick)
        _settled = time.monotonic()


@router.put("/pick", status_code=204)
def make_pick(body: Pick, name: str = Depends(signed_in)):
    if not all(0 <= goals <= 20 for goals in body.score):
        raise HTTPException(422, "Choose between 0 and 20 goals for each side.")
    live = league_of_match(body.home, body.away)
    match = next((f for f in live.fixtures if (f["home"], f["away"]) == (body.home, body.away)), None)
    if not match or match["state"] != "upcoming" or match["kickoff"] <= stamp(now()):
        raise HTTPException(409, "It's too late to pick a score for that match.")
    top = live.league.predict(body.home, body.away)["top_scores"][0]
    with database() as run:
        run("INSERT INTO picks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL) ON CONFLICT (name, season, home, away) "
            "DO UPDATE SET kickoff = excluded.kickoff, pick_home = excluded.pick_home, pick_away = excluded.pick_away, "
            "model_home = excluded.model_home, model_away = excluded.model_away WHERE picks.points IS NULL",
            name, live.code, season_of(match["kickoff"]), body.home, body.away, match["kickoff"], *body.score, top["home"], top["away"])


@router.get("/picks")
def my_picks(name: str = Depends(signed_in)):
    """Your latest picks, newest match first."""
    settle()
    with database() as run:
        rows = run("SELECT league, season, home, away, kickoff, pick_home, pick_away, model_home, model_away, score_home, score_away, "
                   "points, model_points FROM picks WHERE name = ? ORDER BY kickoff DESC, home LIMIT 200", name)
    return [{"league": r[0], "season": r[1], "home": r[2], "away": r[3], "kickoff": r[4], "pick": r[5:7], "model": r[7:9],
             "score": r[9:11] if r[11] is not None else None, "points": r[11], "model_points": r[12]} for r in rows]


@router.get("/leaderboard")
def leaderboard():
    """The best pickers in every league together, with what the model got on the same matches."""
    settle()
    with database() as run:
        rows = run("SELECT u.shown, SUM(p.points) AS total, COUNT(*), SUM(CASE WHEN p.points = 3 THEN 1 ELSE 0 END) AS exact, SUM(p.model_points) "
                   "FROM picks p JOIN users u ON u.name = p.name WHERE p.points IS NOT NULL GROUP BY u.name, u.shown "
                   "ORDER BY total DESC, exact DESC, u.shown LIMIT ?", SHOWN)
    return [{"name": r[0], "points": r[1], "played": r[2], "exact": r[3], "model_points": r[4]} for r in rows]
