"""Runs on SQLite, or on PostgreSQL when TEST_DATABASE_URL is set. CI does both."""
import os
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from backend import accounts, main, picks
from backend.accounts import database, now, stamp
from backend.live import Live

PASSWORD = "correct horse 9"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(Live, "refresh_soon", lambda self: None)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setattr(accounts, "FILE", tmp_path / "accounts.db")
    if url := os.environ.get("TEST_DATABASE_URL"):
        monkeypatch.setenv("DATABASE_URL", url)
        with database() as run:
            for table in ("picks", "sessions", "users"):
                run(f"DELETE FROM {table}")
    else:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(accounts, "_recent", accounts.defaultdict(accounts.deque))
    monkeypatch.setattr(picks, "_settled", float("-inf"))
    with TestClient(main.app) as c:
        yield c


def join(client, name="Striker_9"):
    return client.post("/api/account", json={"name": name, "password": PASSWORD})


def match(hours, state="upcoming", **extra):
    return {"id": 1, "week": 1, "kickoff": stamp(now() + timedelta(hours=hours)), "home": "Arsenal", "away": "Chelsea", "state": state, **extra}


def test_sign_up_out_and_in_again(client):
    assert client.get("/api/me").json() == {"accounts": True, "name": None, "saved": {}}
    made = join(client)
    assert made.status_code == 201
    cookie = made.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert client.get("/api/me").json()["name"] == "Striker_9"
    assert client.put("/api/me/saved", json={"values": {"my-team": "Arsenal"}}).status_code == 204
    old = client.cookies["session"]
    client.delete("/api/session")
    client.cookies.set("session", old)
    assert client.get("/api/me").json()["name"] is None  # the old cookie is worthless, not just forgotten
    client.cookies.clear()
    assert client.post("/api/session", json={"name": "striker_9", "password": "wrong password"}).status_code == 401
    assert client.post("/api/session", json={"name": "nobody", "password": PASSWORD}).status_code == 401
    assert client.post("/api/session", json={"name": "STRIKER_9", "password": PASSWORD}).status_code == 200
    assert client.get("/api/me").json()["saved"] == {"my-team": "Arsenal"}


def test_names_are_unique_and_rules_are_kept(client):
    assert join(client).status_code == 201
    assert join(client, "STRIKER_9").status_code == 409
    for name in ("ab", "a b c", "<script>", "x" * 21):
        assert join(client, name).status_code == 422
    assert join(client, "Admin").status_code == 409
    assert client.post("/api/account", json={"name": "fine_name", "password": "short"}).status_code == 422


def test_nothing_readable_is_stored(client):
    recovery = join(client).json()["recovery"]
    with database() as run:
        everything = str(run("SELECT * FROM users") + run("SELECT * FROM sessions"))
    assert all(secret not in everything for secret in (PASSWORD, recovery, client.cookies["session"]))


def test_recovery_code_works_once_and_signs_everyone_else_out(client):
    recovery = join(client).json()["recovery"]
    old = client.cookies["session"]
    body = {"name": "striker_9", "password": "a new password", "recovery": recovery}
    assert client.post("/api/account/reset", json={**body, "recovery": "0000-0000"}).status_code == 401
    assert client.post("/api/account/reset", json=body).json()["recovery"] != recovery
    assert client.post("/api/account/reset", json=body).status_code == 401
    client.cookies.clear()
    client.cookies.set("session", old)
    assert client.get("/api/me").json()["name"] is None
    client.cookies.clear()
    assert client.post("/api/session", json={"name": "striker_9", "password": PASSWORD}).status_code == 401
    assert client.post("/api/session", json={"name": "striker_9", "password": "a new password"}).status_code == 200


def test_guessing_is_slowed_down(client):
    join(client)
    tries = [client.post("/api/session", json={"name": "striker_9", "password": f"guess {i}"}).status_code for i in range(11)]
    assert tries == [401] * 10 + [429]


def test_sign_ins_run_out(client):
    join(client)
    with database() as run:
        run("UPDATE sessions SET expires = ?", stamp(now() - timedelta(minutes=1)))
    assert client.get("/api/me").json()["name"] is None
    assert client.get("/api/picks").status_code == 401


def test_other_sites_cannot_act_for_you(client):
    join(client)
    for headers in ({"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}):
        assert client.delete("/api/session", headers=headers).status_code == 403
    assert client.get("/api/me").json()["name"] == "Striker_9"
    assert client.delete("/api/session", headers={"origin": "http://testserver", "sec-fetch-site": "same-origin"}).status_code == 204
    assert client.put("/api/me/saved", json={"values": {"a": "x" * 60_000}}).status_code == 413


def test_picks_close_at_kick_off_then_score_against_the_model(client, monkeypatch):
    pick = {"home": "Arsenal", "away": "Chelsea", "score": [2, 1]}
    assert client.put("/api/pick", json=pick).status_code == 401
    join(client)
    monkeypatch.setattr(main.live, "fixtures", [match(2)])
    assert client.put("/api/pick", json={**pick, "score": [0, 0]}).status_code == 204
    assert client.put("/api/pick", json=pick).status_code == 204  # replaces the first one
    assert client.put("/api/pick", json={**pick, "score": [-1, 0]}).status_code == 422
    mine, = client.get("/api/picks").json()
    assert mine["pick"] == [2, 1] and mine["points"] is None and client.get("/api/leaderboard").json() == []

    for late in (match(-0.1), match(2, "live", score=[0, 0])):
        monkeypatch.setattr(main.live, "fixtures", [late])
        assert client.put("/api/pick", json=pick).status_code == 409

    over = match(-3, "finished", score=[2, 1])
    monkeypatch.setattr(main.live, "fixtures", [over])
    monkeypatch.setattr(picks, "_settled", float("-inf"))
    with database() as run:
        run("UPDATE picks SET kickoff = ?", over["kickoff"])
    mine, = client.get("/api/picks").json()
    assert (mine["points"], mine["score"]) == (3, [2, 1]) and mine["model_points"] == picks.points(mine["model"], (2, 1))
    top, = client.get("/api/leaderboard").json()
    assert (top["name"], top["points"], top["exact"], top["played"]) == ("Striker_9", 3, 1, 1)


def test_points():
    assert [picks.points(p, (2, 1)) for p in ((2, 1), (1, 0), (1, 1), (0, 3))] == [3, 1, 0, 0]
    assert picks.points((1, 1), (0, 0)) == 1


def test_deleting_an_account_removes_everything(client, monkeypatch):
    join(client)
    monkeypatch.setattr(main.live, "fixtures", [match(2)])
    client.put("/api/pick", json={"home": "Arsenal", "away": "Chelsea", "score": [1, 0]})
    assert client.post("/api/account/delete", json={"password": "not my password"}).status_code == 401
    assert client.post("/api/account/delete", json={"password": PASSWORD}).status_code == 204
    with database() as run:
        assert [run(f"SELECT COUNT(*) FROM {t}")[0][0] for t in ("users", "sessions", "picks")] == [0, 0, 0]


def test_accounts_stay_off_on_render_without_a_database(client, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert client.get("/api/me").json()["accounts"] is False
    assert join(client).status_code == 503
    assert client.get("/api/results").status_code == 200  # guests can still play


def test_a_database_that_is_down_does_not_take_the_site_with_it(client, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@127.0.0.1:1/none")
    answer = join(client)
    assert answer.status_code == 503 and "secret" not in answer.text
    assert client.get("/api/me").status_code == client.get("/api/home").status_code == 200
