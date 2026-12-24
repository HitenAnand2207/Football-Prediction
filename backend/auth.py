"""Username and password accounts with server-side sessions.

- Passwords are hashed with bcrypt.
- The browser holds a random token in an HttpOnly cookie; the database holds only its hash,
  so a leaked database cannot be used to sign in, and signing out really ends the session.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time
from typing import Annotated

import bcrypt
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, insert, select
from sqlalchemy.exc import IntegrityError

from backend.db import sessions, users

COOKIE = "session"
SESSION_SECONDS = 14 * 24 * 3600
SECURE_COOKIE = os.environ.get("COOKIE_SECURE", "").lower() in {"1", "true"}
BCRYPT_ROUNDS = 10  # OWASP's minimum; higher is very slow on a free 0.1-CPU host
# Checked when the username does not exist, so both failures take the same time.
_DUMMY_HASH = bcrypt.hashpw(b"no such user", bcrypt.gensalt(BCRYPT_ROUNDS))

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RateLimiter:
    """Sliding window, in memory. Enough for the single process this app runs as."""

    def __init__(self, limit: int, seconds: int):
        self.limit, self.seconds = limit, seconds
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if now - v[-1] < self.seconds}
            recent = [t for t in self._hits.get(key, []) if now - t < self.seconds]
            if len(recent) >= self.limit:
                raise HTTPException(429, "Too many attempts. Wait a few minutes and try again.")
            self._hits[key] = [*recent, now]

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)


login_limit = RateLimiter(10, 300)      # per username
register_limit = RateLimiter(30, 3600)  # for the whole site: client IPs can be spoofed behind a proxy


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=24, pattern=r"^[A-Za-z0-9_-]+$")
    password: str = Field(min_length=10, max_length=72)

    @field_validator("password")
    @classmethod
    def fits_bcrypt(cls, value: str) -> str:
        if len(value.encode()) > 72:
            raise ValueError("Password is too long")
        return value


class PasswordOnly(BaseModel):
    password: str = Field(max_length=72)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _password_ok(password: str, hashed: str | bytes) -> bool:
    raw = password.encode()
    return len(raw) <= 72 and bcrypt.checkpw(raw, hashed if isinstance(hashed, bytes) else hashed.encode())


def current_user_optional(request: Request) -> dict | None:
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    query = (
        select(users.c.id, users.c.username, users.c.password_hash)
        .join(sessions, sessions.c.user_id == users.c.id)
        .where(sessions.c.token_hash == _hash_token(token), sessions.c.expires_at > int(time.time()))
    )
    with request.app.state.engine.connect() as db:
        row = db.execute(query).mappings().first()
    return dict(row) if row else None


OptionalUser = Annotated[dict | None, Depends(current_user_optional)]


def current_user(user: OptionalUser) -> dict:
    if user is None:
        raise HTTPException(401, "Sign in to do that.")
    return user


User = Annotated[dict, Depends(current_user)]


def _start_session(db, response: Response, user_id: int) -> None:
    token, now = secrets.token_urlsafe(32), int(time.time())
    db.execute(delete(sessions).where(sessions.c.expires_at <= now))
    db.execute(insert(sessions).values(
        token_hash=_hash_token(token), user_id=user_id, expires_at=now + SESSION_SECONDS))
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, secure=SECURE_COOKIE, samesite="lax")


def _clear_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE, httponly=True, secure=SECURE_COOKIE, samesite="lax")


@router.post("/register", status_code=201)
def register(body: Credentials, request: Request, response: Response):
    register_limit.check("all")
    hashed = bcrypt.hashpw(body.password.encode(), bcrypt.gensalt(BCRYPT_ROUNDS)).decode()
    try:
        with request.app.state.engine.begin() as db:
            user_id = db.execute(insert(users).values(
                username=body.username, username_key=body.username.lower(), password_hash=hashed,
            )).inserted_primary_key[0]
            _start_session(db, response, user_id)
    except IntegrityError:
        raise HTTPException(409, "That username is taken. Try another.") from None
    return {"username": body.username}


@router.post("/login")
def login(body: Credentials, request: Request, response: Response):
    key = body.username.lower()
    login_limit.check(key)
    with request.app.state.engine.begin() as db:
        row = db.execute(select(users).where(users.c.username_key == key)).mappings().first()
        ok = _password_ok(body.password, row["password_hash"] if row else _DUMMY_HASH)
        if not row or not ok:
            raise HTTPException(401, "Username or password is wrong.")
        _start_session(db, response, row["id"])
    login_limit.reset(key)
    return {"username": row["username"]}


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response):
    if token := request.cookies.get(COOKIE):
        with request.app.state.engine.begin() as db:
            db.execute(delete(sessions).where(sessions.c.token_hash == _hash_token(token)))
    _clear_cookie(response)


@router.get("/me")
def me(user: OptionalUser):
    return {"username": user["username"] if user else None}


@router.post("/delete-account", status_code=204)
def delete_account(body: PasswordOnly, user: User, request: Request, response: Response):
    key = user["username"].lower()
    login_limit.check(key)
    if not _password_ok(body.password, user["password_hash"]):
        raise HTTPException(403, "That password is wrong.")
    with request.app.state.engine.begin() as db:
        db.execute(delete(users).where(users.c.id == user["id"]))  # sessions and picks go with it
    login_limit.reset(key)
    _clear_cookie(response)
