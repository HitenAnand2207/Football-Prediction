"""HTTP API, plus the built frontend when it exists.

    uvicorn backend.main:app --reload

The API is for this site only: browsers refuse to let other sites read it, and it has no public guide.
Accounts are in backend/accounts.py and score picks in backend/picks.py.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from backend import accounts, fpl, news, picks, record
from backend.http import get
from backend.leagues import LEAGUES, LeagueCode, league_of, league_of_match
from backend.live import ARTIFACTS, Live
from backend.squads import player_list, squad_view

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
live = LEAGUES["pl"]
MAX_BODY = 50_000
SITE = os.environ.get("RENDER_EXTERNAL_URL", "http://localhost:8000")  # set by Render
locked = record.load()
SEASON_CHECK = json.loads((ARTIFACTS / "season.json").read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    for league in LEAGUES.values():
        league.refresh_soon()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.include_router(accounts.router)
app.include_router(picks.router)


@app.middleware("http")
async def headers(request: Request, call_next):
    refused = None
    if request.method not in ("GET", "HEAD"):  # only this site may change anything
        origin = request.headers.get("origin")
        if (origin and urlsplit(origin).netloc != request.headers.get("host")) or request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            refused = JSONResponse({"detail": "That request came from another site."}, 403)
        elif "transfer-encoding" in request.headers or int(request.headers.get("content-length", 0)) > MAX_BODY:
            refused = JSONResponse({"detail": "That's too much to send."}, 413)
    response = refused or await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    return response


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta(league: LeagueCode = "pl"):
    live = LEAGUES[league]
    live.refresh_soon()
    return {**live.league.meta(), "name": live.name, "has_chances": live.has_chances, "players_updated": live.updated}


def next_matches(live: Live, count: int, team: str | None = None) -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    league = live.league
    upcoming = [f for f in live.fixtures if f["state"] == "upcoming" and f["kickoff"] > now
                and {f["home"], f["away"]} <= set(league.teams) and team in (None, f["home"], f["away"])][:count]
    found = []
    for f in upcoming:
        p = league.predict(f["home"], f["away"])
        found.append({**f, "probabilities": p["probabilities"], "top_score": [p["top_scores"][0]["home"], p["top_scores"][0]["away"]]})
    return found


@app.get("/api/fixtures")
def fixtures(league: LeagueCode = "pl"):
    """The next matches, with win, draw and loss chances."""
    return next_matches(LEAGUES[league], 10)


@app.get("/api/live")
def live_scores(league: LeagueCode = "pl"):
    """Matches being played now, and those that kicked off in the last 12 hours."""
    live = LEAGUES[league]
    live.refresh_scores()
    return live.recent_matches()


@app.get("/api/lineup")
def real_lineup(home: str = Query(max_length=40), away: str = Query(max_length=40)):
    """Who started and came on, home side first. Null before kick-off and once a match is 12 hours old."""
    live = league_of_match(home, away)
    live.refresh_scores()
    return live.lineup(home, away)


@app.get("/api/team")
def team_matches(team: str = Query(max_length=40)):
    """A club's last five matches, newest first and including one being played, and its next five."""
    live = league_of(team)
    live.refresh_scores()
    played = [f for f in live.fixtures if f["state"] != "upcoming" and team in (f["home"], f["away"])]
    return {"played": played[-5:][::-1], "next": next_matches(live, 5, team)}


@app.get("/api/predict")
def predict(home: str = Query(max_length=40), away: str = Query(max_length=40)):
    """Every scoreline, plus each player's chance of scoring, assisting and being booked (Premier League only)."""
    live = league_of_match(home, away)
    if home == away:
        raise HTTPException(422, "Pick two different teams.")
    match = live.league.predict(home, away)
    goals = match["expected_goals"]
    players = live.players if live.has_chances else []
    return {**match, "squads": {"home": squad_view(players, home, goals[0]), "away": squad_view(players, away, goals[1])}}


@app.get("/api/players")
def players(league: LeagueCode = "pl"):
    """Every player's season. The Premier League adds fitness news and chances in the next match."""
    live = LEAGUES[league]
    upcoming = next_matches(live, 30)
    return player_list(live.players, upcoming, (lambda h, a: live.league.predict(h, a)["expected_goals"]) if live.has_chances else None)


_histories: dict[int, tuple[float, list[dict]]] = {}


@app.get("/api/player/{player_id}")
def player_history(player_id: int):
    """A Premier League player's last ten matches, newest first."""
    if player_id not in {p["id"] for p in live.players}:
        raise HTTPException(404, "That player is not in this season's Premier League data.")
    loaded, matches = _histories.get(player_id, (0.0, None))
    if matches is None or time.monotonic() - loaded > 1800:
        try:
            clubs = fpl.club_names(json.loads(get(f"{fpl.BASE}/bootstrap-static/"))) if not live._names else live._names[0]
            matches = fpl.history(json.loads(get(f"{fpl.BASE}/element-summary/{player_id}/")), clubs)
        except (OSError, ValueError) as error:
            if matches is None:  # otherwise keep the last good copy
                raise HTTPException(503, "Match history isn't available right now. Try again in a few minutes.") from error
        _histories[player_id] = (time.monotonic(), matches)
    return matches


@app.get("/api/news")
def team_news(team: str = Query(max_length=40)):
    """Recent headlines about a club, linking to the publisher."""
    league_of(team)
    return news.headlines(team)


@app.get("/api/table")
def table(league: LeagueCode = "pl"):
    return LEAGUES[league].league.table


@app.get("/api/season")
def season(league: LeagueCode = "pl"):
    """How the season could finish, from playing the rest of it 10,000 times."""
    return {"rows": LEAGUES[league].projection(), "relegated": LEAGUES[league].relegated, "check": SEASON_CHECK}


@app.get("/api/home")
def home():
    """Something from every league. Title chances are left out until they have been worked out."""
    leagues, upcoming = [], []
    for code, live in LEAGUES.items():
        live.refresh_soon()
        rows = {r["kind"]: r["accuracy"] for r in live.league.evaluation["rows"]}
        ready = live._projection[1] if live._projection[0] is live.league else []
        favourites = sorted(ready, key=lambda r: -r["title"])[:3]
        leagues.append({"code": code, "name": live.name, "leader": live.league.table[0]["team"], "accuracy": rows["model"],
                        "market": rows.get("market"), "tested": live.league.evaluation["matches"],
                        "favourites": [{"team": r["team"], "title": r["title"]} for r in favourites]})
        upcoming += [{**f, "league": code} for f in next_matches(live, 10)]
    week = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    soon = [f for f in upcoming if f["kickoff"] < week] or upcoming
    return {"leagues": leagues, "next": sorted(upcoming, key=lambda f: f["kickoff"])[:12],
            "surest": sorted(soon, key=lambda f: -max(f["probabilities"]))[:5]}


@app.get("/api/evaluation")
def evaluation(league: LeagueCode = "pl"):
    return LEAGUES[league].league.evaluation


@app.get("/api/record")
def public_record():
    """Predictions locked before kick-off, how they turned out, and the Bitcoin block that proves when."""
    return record.view(locked, {code: x.fixtures for code, x in LEAGUES.items()},
                       [m for x in LEAGUES.values() for m in x.league.all_matches])


@app.get("/api/record/{file}")
def record_file(file: str):
    """A locked file (0001.json) or its OpenTimestamps proof (0001.ots), byte for byte."""
    name, _, kind = file.partition(".")
    if kind not in ("json", "ots") or name not in [lock["name"] for lock in locked["locks"]]:
        raise HTTPException(404, "There is no such file in the record.")
    return FileResponse(record.FOLDER / file, media_type="application/octet-stream", filename=file)


@app.get("/api/challenge")
def next_challenge(league: LeagueCode = "pl"):
    """A random past match, with the form each team had before it."""
    past = LEAGUES[league].league
    return past.challenge(random.choice(past.challenge_ids))


@app.get("/api/challenge/{match_id}")
def reveal(match_id: str, pick: int = Query(ge=0, le=2)):
    """The result, and what the model said before the match. Nothing is stored."""
    for live in LEAGUES.values():
        if match_id in live.league.backtest:
            return live.league.reveal(match_id, pick)
    raise HTTPException(404, "That match is not part of the challenge.")


@app.get("/api/{path:path}", include_in_schema=False)
def unknown_api(path: str):
    raise HTTPException(404, "Not found")


PAGES = {
    "": ("Football predictions for five leagues", "Every scoreline, title race and relegation fight in the Premier League, La Liga, Serie A, Bundesliga and Ligue 1."),
    "play": ("Pick the score", "Guess the score of the next {} matches, earn points and try to beat the model."),
    "account": ("Your account", "Sign in, make an account or carry on as a guest."),
    "predict": ("{} predictions", "Pick two {} teams and see the chance of every scoreline, from a model tested against bookmaker odds."),
    "my-team": ("Follow your {} team", "Live scores, next matches and news for your {} club."),
    "players": ("{} player updates", "Goals, assists, form and fitness news for every {} player."),
    "challenge": ("Can you beat the model?", "Guess real {} results using only what was known before kick-off."),
    "table": ("{} table and title chances", "The {} table, who could win the title or go down, and how strong each team is now."),
    "accuracy": ("How accurate are the {} predictions?", "Tested on {} matches the model hadn't seen, next to bookmaker odds."),
    "record": ("Predictions locked in Bitcoin before kick-off", "Every prediction is timestamped before the match, so any later edit would show. Check it yourself."),
    "privacy": ("Privacy", "No ads or tracking. What is saved with and without an account, and how to delete it."),
    "terms": ("Terms of use", "Who runs Coupon, what its predictions are and aren't, and where the data comes from."),
}


def page_head(path: str, query) -> str:
    """The title and link preview for a page. Search engines and chat apps read this without running the site."""
    league = LEAGUES.get(query.get("league"), live)
    title, text = (part.format(league.name) for part in PAGES.get(path, PAGES[""]))
    home, away = query.get("home"), query.get("away")
    if path == "predict" and home != away:
        for league in LEAGUES.values():
            if {home, away} <= set(league.league.teams):
                chances = league.league.predict(home, away)["probabilities"]
                title = f"{home} v {away} prediction"
                text = f"{home} win {chances[0]:.0%}, draw {chances[1]:.0%}, {away} win {chances[2]:.0%}. See the chance of every score."
    title, text = escape(f"{title} | Coupon"), escape(text)
    return (f'<title>{title}</title><meta name="description" content="{text}" /><meta property="og:title" content="{title}" />'
            f'<meta property="og:description" content="{text}" /><meta property="og:type" content="website" />'
            f'<meta property="og:image" content="{SITE}/preview.png" /><meta name="twitter:card" content="summary_large_image" />')


@app.get("/robots.txt", include_in_schema=False)
def robots():
    return PlainTextResponse(f"User-agent: *\nDisallow: /api/\nSitemap: {SITE}/sitemap.xml\n")


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap():
    links = [f"/{page}{suffix}" for suffix in ("", *(f"?league={code}" for code in LEAGUES if code != "pl"))
             for page in PAGES if page != "account" and (not suffix or page not in ("", "record", "privacy", "terms"))]
    for code, league in LEAGUES.items():
        links += [f"/predict?{urlencode({'home': f['home'], 'away': f['away'], **({'league': code} if code != 'pl' else {})})}"
                  for f in next_matches(league, 20)]
    urls = "".join(f"<url><loc>{escape(SITE + link)}</loc></url>" for link in links)
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
                    media_type="application/xml")


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend(path: str, request: Request):
        if path == "" and {"home", "away"} <= set(request.query_params):  # links shared before there was a home page
            return RedirectResponse(f"/predict?{request.url.query}", 308)
        file = (DIST / path).resolve()
        if path not in ("", "index.html") and file.is_file() and file.is_relative_to(DIST):
            return FileResponse(file)
        page = (DIST / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(re.sub(r"<title>.*?</title>", lambda _: page_head(path, request.query_params), page))
