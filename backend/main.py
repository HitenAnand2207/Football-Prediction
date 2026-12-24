"""HTTP API, plus the built frontend when it exists.

    uvicorn backend.main:app --reload
"""
from __future__ import annotations

import random
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, insert, select, text
from sqlalchemy.exc import IntegrityError

from backend import auth
from backend.db import make_engine, metadata, picks, users
from backend.league import League

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MIN_PICKS_TO_RANK = 10
league = League()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = make_engine()
    metadata.create_all(app.state.engine)
    yield
    app.state.engine.dispose()


app = FastAPI(title="Football Prediction API", version="2.0.0", lifespan=lifespan)
app.include_router(auth.router)


@app.middleware("http")
async def security(request: Request, call_next):
    # A browser always sends Origin on cross-site POSTs, so this blocks forged requests.
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "Request came from another site."}, 403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    if request.url.path != "/docs":  # Swagger UI loads from a CDN
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    """Does not touch the database, so uptime checks don't keep it awake."""
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return league.meta()


@app.get("/api/predict")
def predict(home: str = Query(max_length=40), away: str = Query(max_length=40)):
    for team in (home, away):
        if team not in league.teams:
            raise HTTPException(404, "That team is not in this season's data.")
    if home == away:
        raise HTTPException(422, "Pick two different teams.")
    return league.predict(home, away)


@app.get("/api/table")
def table():
    return league.table


@app.get("/api/evaluation")
def evaluation():
    return {**league.evaluation, "params": league.params}


def _record(db, user_id: int) -> dict:
    played, correct, model_correct = db.execute(
        select(func.count(), func.coalesce(func.sum(picks.c.correct), 0),
               func.coalesce(func.sum(picks.c.model_correct), 0)).where(picks.c.user_id == user_id)).one()
    return {"played": played, "correct": correct, "model_correct": model_correct}


@app.get("/api/challenge")
def next_challenge(user: auth.OptionalUser, request: Request):
    """A random past match. Signed-in users never get the same one twice."""
    done, record = set(), None
    if user:
        with request.app.state.engine.connect() as db:
            done = set(db.scalars(select(picks.c.match_id).where(picks.c.user_id == user["id"])))
            record = _record(db, user["id"])
    remaining = [i for i in league.challenge_ids if i not in done]
    return {"match": league.challenge(random.choice(remaining)) if remaining else None, "record": record}


class Pick(BaseModel):
    match_id: str = Field(max_length=80)
    pick: int = Field(ge=0, le=2)


@app.post("/api/challenge")
def submit_pick(body: Pick, user: auth.OptionalUser, request: Request):
    if body.match_id not in league.backtest:
        raise HTTPException(404, "That match is not part of the challenge.")
    outcome = league.reveal(body.match_id, body.pick)
    if not user:
        return {**outcome, "record": None}
    engine = request.app.state.engine
    try:
        with engine.begin() as db:
            db.execute(insert(picks).values(
                user_id=user["id"], match_id=body.match_id, pick=body.pick,
                correct=int(outcome["correct"]), model_correct=int(outcome["model_correct"])))
    except IntegrityError:
        raise HTTPException(409, "You have already picked this match.") from None
    with engine.connect() as db:
        return {**outcome, "record": _record(db, user["id"])}


@app.get("/api/leaderboard")
def leaderboard(request: Request):
    played, correct = func.count(), func.sum(picks.c.correct)
    query = (
        select(users.c.username, played.label("played"), correct.label("correct"),
               func.sum(picks.c.model_correct).label("model_correct"))
        .join(picks, picks.c.user_id == users.c.id).group_by(users.c.id, users.c.username)
        .having(played >= MIN_PICKS_TO_RANK)
        .order_by((correct * 1.0 / played).desc(), text("played DESC")).limit(20)
    )
    with request.app.state.engine.connect() as db:
        return {"min_picks": MIN_PICKS_TO_RANK, "rows": [dict(r) for r in db.execute(query).mappings()]}


@app.api_route("/api/{path:path}", methods=["GET", "POST"], include_in_schema=False)
def unknown_api(path: str):
    raise HTTPException(404, "Not found")


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend(path: str):
        file = (DIST / path).resolve()
        return FileResponse(file if path and file.is_file() and file.is_relative_to(DIST) else DIST / "index.html")
