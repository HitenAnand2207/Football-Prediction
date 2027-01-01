"""Accounts: sign up, sign in, saved choices and score picks.

Uses PostgreSQL when DATABASE_URL is set and a local SQLite file otherwise. On Render the disk is wiped at
every deploy, so without DATABASE_URL accounts stay switched off there and visitors play as guests.
No email address is collected. A recovery code, shown once, resets a forgotten password.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

log = logging.getLogger("uvicorn.error")
FILE = Path(__file__).resolve().parent.parent / "accounts.db"
DAYS = 30  # how long a sign-in lasts
RESERVED = {"admin", "coupon", "guest", "model", "the_model"}
TABLES = (
    "CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, shown TEXT NOT NULL, password TEXT NOT NULL, "
    "recovery TEXT NOT NULL, saved TEXT NOT NULL, created TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, name TEXT NOT NULL, expires TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS picks (name TEXT NOT NULL, league TEXT NOT NULL, season INTEGER NOT NULL, home TEXT NOT NULL, "
    "away TEXT NOT NULL, kickoff TEXT NOT NULL, pick_home INTEGER NOT NULL, pick_away INTEGER NOT NULL, "
    "model_home INTEGER NOT NULL, model_away INTEGER NOT NULL, score_home INTEGER, score_away INTEGER, "
    "points INTEGER, model_points INTEGER, PRIMARY KEY (name, season, home, away))",
)
_ready: set[str] = set()


def enabled() -> bool:
    return bool(os.environ.get("DATABASE_URL")) or not os.environ.get("RENDER")


@contextmanager
def database():
    """Gives run(sql, *values) -> rows. Everything inside is saved together, or not at all.

    shortcut: one connection per request, add a pool if the site gets busy.
    """
    if not enabled():
        raise HTTPException(503, "Accounts aren't switched on yet. You can play as a guest.")
    url = os.environ.get("DATABASE_URL", "")
    try:
        if url:
            import psycopg
            connection = psycopg.connect(url, connect_timeout=10)
        else:
            connection = sqlite3.connect(FILE, timeout=10)
    except Exception as error:
        log.warning("Could not reach the accounts database: %s", type(error).__name__)  # the message can hold the address
        raise HTTPException(503, "Accounts aren't available right now. Try again in a minute.") from None

    def run(sql: str, *values) -> list[tuple]:
        cursor = connection.execute(sql.replace("?", "%s") if url else sql, values)
        return cursor.fetchall() if cursor.description else []

    try:
        key = url or str(FILE)
        if key not in _ready:
            for table in TABLES:
                run(table)
            connection.commit()
            _ready.add(key)
        yield run
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


# Passwords

_hashing = threading.Semaphore(2)  # each hash takes 16 MB, and the free server is small


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    with _hashing:
        return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=5).hex()}"


NOBODY = hash_password(secrets.token_hex())


def password_matches(password: str, stored: str) -> bool:
    return hmac.compare_digest(hash_password(password, bytes.fromhex(stored.split("$")[0])), stored)


def digest(secret: str) -> str:
    """For sign-in tokens and recovery codes, which are too random to guess and so need no slow hash."""
    return hashlib.sha256(secret.encode()).hexdigest()


# Limits. Kept in memory: a restart forgets them, which is fine for slowing down guessing.

_recent: dict[str, deque[float]] = defaultdict(deque)
_recent_lock = threading.Lock()


def limit(key: str, most: int, seconds: int) -> None:
    with _recent_lock:
        if len(_recent) > 10_000:
            _recent.clear()
        times, at = _recent[key], time.monotonic()
        while times and times[0] < at - seconds:
            times.popleft()
        if len(times) >= most:
            raise HTTPException(429, "Too many tries. Wait a few minutes, then try again.")
        times.append(at)


# Sign up, in and out

class Login(BaseModel):
    name: str = Field(max_length=40)
    password: str = Field(max_length=128)


class Reset(Login):
    recovery: str = Field(max_length=40)


class Password(BaseModel):
    password: str = Field(max_length=128)


class Saved(BaseModel):
    values: dict[str, str] = Field(max_length=60)


router = APIRouter(prefix="/api")


def check_new(name: str, password: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_]{3,20}", name):
        raise HTTPException(422, "Use 3 to 20 letters, numbers or underscores for the name.")
    if name.lower() in RESERVED:
        raise HTTPException(409, "That name is taken. Try another.")
    check_password(name, password)


def check_password(name: str, password: str) -> None:
    if len(password) < 10 or password.lower() == name.lower():
        raise HTTPException(422, "Use at least 10 characters for the password, and not your name.")


def start_session(run, response: Response, name: str) -> None:
    token = secrets.token_urlsafe(32)
    run("DELETE FROM sessions WHERE expires < ?", stamp(now()))
    run("INSERT INTO sessions VALUES (?, ?, ?)", digest(token), name, stamp(now() + timedelta(days=DAYS)))
    response.set_cookie("session", token, max_age=DAYS * 86400, httponly=True, samesite="lax",
                        secure=os.environ.get("RENDER_EXTERNAL_URL", "").startswith("https"))


def new_recovery() -> str:
    return "-".join(secrets.token_hex(2) for _ in range(5))


def signed_in(session: str | None = Cookie(None, max_length=100)) -> str:
    """The name of the person asking, in lower case."""
    if session:
        with database() as run:
            found = run("SELECT name FROM sessions WHERE token = ? AND expires > ?", digest(session), stamp(now()))
        if found:
            return found[0][0]
    raise HTTPException(401, "Sign in first.")


@router.get("/me")
def me(session: str | None = Cookie(None, max_length=100)):
    if session and enabled():
        with database() as run:
            found = run("SELECT u.shown, u.saved FROM sessions s JOIN users u ON u.name = s.name WHERE s.token = ? AND s.expires > ?",
                        digest(session), stamp(now()))
        if found:
            return {"accounts": True, "name": found[0][0], "saved": json.loads(found[0][1])}
    return {"accounts": enabled(), "name": None, "saved": {}}


@router.post("/account", status_code=201)
def sign_up(body: Login, request: Request, response: Response):
    check_new(body.name, body.password)
    # The address can be faked behind a proxy, so there is a limit for everyone together too.
    limit(f"join {request.headers.get('x-forwarded-for', '').split(',')[0] or (request.client.host if request.client else '')}", 10, 3600)
    limit("join", 200, 3600)
    recovery = new_recovery()
    with database() as run:
        added = run("INSERT INTO users VALUES (?, ?, ?, ?, '{}', ?) ON CONFLICT DO NOTHING RETURNING name",
                    body.name.lower(), body.name, hash_password(body.password), digest(recovery), stamp(now()))
        if not added:
            raise HTTPException(409, "That name is taken. Try another.")
        start_session(run, response, body.name.lower())
    return {"name": body.name, "recovery": recovery}


@router.post("/session")
def sign_in(body: Login, response: Response):
    name = body.name.lower()
    limit(f"enter {name}", 10, 900)
    with database() as run:
        found = run("SELECT shown, password FROM users WHERE name = ?", name)
    # An unknown name takes as long as a wrong password, so the time taken gives nothing away.
    if not password_matches(body.password, found[0][1] if found else NOBODY) or not found:
        raise HTTPException(401, "That name and password don't match.")
    with database() as run:
        start_session(run, response, name)
    return {"name": found[0][0]}


@router.delete("/session", status_code=204)
def sign_out(response: Response, session: str | None = Cookie(None, max_length=100)):
    if session:
        with database() as run:
            run("DELETE FROM sessions WHERE token = ?", digest(session))
    response.delete_cookie("session")


@router.post("/account/reset")
def reset(body: Reset, response: Response):
    name, recovery = body.name.lower(), new_recovery()
    limit(f"reset {name}", 10, 900)
    check_password(name, body.password)
    with database() as run:
        found = run("UPDATE users SET password = ?, recovery = ? WHERE name = ? AND recovery = ? RETURNING shown",
                    hash_password(body.password), digest(recovery), name, digest(body.recovery.strip().lower()))
        if not found:
            raise HTTPException(401, "That name and recovery code don't match.")
        run("DELETE FROM sessions WHERE name = ?", name)  # signs out whoever else was in
        start_session(run, response, name)
    return {"name": found[0][0], "recovery": recovery}


@router.post("/account/delete", status_code=204)
def delete_account(body: Password, response: Response, name: str = Depends(signed_in)):
    limit(f"enter {name}", 10, 900)
    with database() as run:
        if not password_matches(body.password, run("SELECT password FROM users WHERE name = ?", name)[0][0]):
            raise HTTPException(401, "That password isn't right.")
        for table in ("picks", "sessions", "users"):
            run(f"DELETE FROM {table} WHERE name = ?", name)
    response.delete_cookie("session")


@router.put("/me/saved", status_code=204)
def save(body: Saved, name: str = Depends(signed_in)):
    """Team, followed players and challenge score, so they follow you to another device."""
    text = json.dumps(body.values)
    if len(text) > 20_000:
        raise HTTPException(413, "That's too much to save.")
    with database() as run:
        run("UPDATE users SET saved = ? WHERE name = ?", text, name)
