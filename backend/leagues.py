"""The five leagues, and finding the one a club plays in."""
from __future__ import annotations

from typing import Literal

from fastapi import HTTPException

from backend.espn import others
from backend.live import Live

LEAGUES: dict[str, Live] = {live.code: live for live in (Live(), *others())}
LeagueCode = Literal["pl", "laliga", "seriea", "bundesliga", "ligue1"]


def league_of(team: str) -> Live:
    for live in LEAGUES.values():
        if team in live.league.teams:
            return live
    raise HTTPException(404, "That team is not in this season's data.")


def league_of_match(home: str, away: str) -> Live:
    live = league_of(home)
    if league_of(away) is not live:
        raise HTTPException(422, "Those teams play in different leagues.")
    return live
