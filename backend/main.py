"""HTTP API, plus the built frontend when it exists.

    uvicorn backend.main:app --reload

There are no accounts and no database. Anyone may call the API from any site.
"""
from __future__ import annotations

import random
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import news, record
from backend.live import Live
from backend.squads import squad_view

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
live = Live()
locked = record.load()


@asynccontextmanager
async def lifespan(app: FastAPI):
    live.refresh_soon()
    yield


app = FastAPI(title="Football Prediction API", version="3.0.0", lifespan=lifespan,
              description="Free and open. Premier League match, scoreline and player predictions.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path != "/docs":  # Swagger UI loads from a CDN
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    return response


def known_team(name: str) -> str:
    if name not in live.league.teams:
        raise HTTPException(404, "That team is not in this season's data.")
    return name


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    live.refresh_soon()
    return {**live.league.meta(), "players_updated": live.updated}


def next_matches(count: int, team: str | None = None) -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    league = live.league
    upcoming = [f for f in live.fixtures if f["state"] == "upcoming" and f["kickoff"] > now
                and {f["home"], f["away"]} <= set(league.teams) and team in (None, f["home"], f["away"])][:count]
    return [{**f, "probabilities": league.predict(f["home"], f["away"])["probabilities"]} for f in upcoming]


@app.get("/api/fixtures")
def fixtures():
    """The next matches, with win, draw and loss chances."""
    return next_matches(10)


@app.get("/api/live")
def live_scores():
    """Matches being played now, and those that kicked off in the last 12 hours."""
    live.refresh_scores()
    return live.recent_matches()


@app.get("/api/lineup")
def real_lineup(home: str = Query(max_length=40), away: str = Query(max_length=40)):
    """Who started and came on, home side first. Null before kick-off and once a match is 12 hours old."""
    known_team(home), known_team(away)
    live.refresh_scores()
    return live.lineup(home, away)


@app.get("/api/team")
def team_matches(team: str = Query(max_length=40)):
    """A club's last five matches, newest first and including one being played, and its next five."""
    known_team(team)
    live.refresh_scores()
    played = [f for f in live.fixtures if f["state"] != "upcoming" and team in (f["home"], f["away"])]
    return {"played": played[-5:][::-1], "next": next_matches(5, team)}


@app.get("/api/predict")
def predict(home: str = Query(max_length=40), away: str = Query(max_length=40)):
    """Every scoreline, plus each player's chance of scoring, assisting and being booked."""
    known_team(home), known_team(away)
    if home == away:
        raise HTTPException(422, "Pick two different teams.")
    match = live.league.predict(home, away)
    goals = match["expected_goals"]
    return {**match, "squads": {"home": squad_view(live.players, home, goals[0]), "away": squad_view(live.players, away, goals[1])}}


@app.get("/api/news")
def team_news(team: str = Query(max_length=40)):
    """Recent headlines about a club, linking to the publisher."""
    return news.headlines(known_team(team))


@app.get("/api/table")
def table():
    return live.league.table


@app.get("/api/evaluation")
def evaluation():
    return live.league.evaluation


@app.get("/api/record")
def public_record():
    """Predictions locked before kick-off, how they turned out, and the Bitcoin block that proves when."""
    return record.view(locked, live.fixtures, live.league.all_matches)


@app.get("/api/record/{file}")
def record_file(file: str):
    """A locked file (0001.json) or its OpenTimestamps proof (0001.ots), byte for byte."""
    name, _, kind = file.partition(".")
    if kind not in ("json", "ots") or name not in [lock["name"] for lock in locked["locks"]]:
        raise HTTPException(404, "There is no such file in the record.")
    return FileResponse(record.FOLDER / file, media_type="application/octet-stream", filename=file)


@app.get("/api/challenge")
def next_challenge():
    """A random past match, with the form each team had before it."""
    return live.league.challenge(random.choice(live.league.challenge_ids))


@app.get("/api/challenge/{match_id}")
def reveal(match_id: str, pick: int = Query(ge=0, le=2)):
    """The result, and what the model said before the match. Nothing is stored."""
    if match_id not in live.league.backtest:
        raise HTTPException(404, "That match is not part of the challenge.")
    return live.league.reveal(match_id, pick)


@app.get("/api/{path:path}", include_in_schema=False)
def unknown_api(path: str):
    raise HTTPException(404, "Not found")


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend(path: str):
        file = (DIST / path).resolve()
        return FileResponse(file if path and file.is_file() and file.is_relative_to(DIST) else DIST / "index.html")
