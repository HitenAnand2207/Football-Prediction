import os

import pytest
from fastapi.testclient import TestClient

from backend import auth, main
from backend.db import make_engine, metadata
from backend.league import League
from backend.scoring import outcome_probabilities, score_grid

PASSWORD = "correct horse battery"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Set TEST_DATABASE_URL to an EMPTY database to test on Postgres. Its tables are dropped.
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    engine = make_engine()
    metadata.drop_all(engine)
    engine.dispose()
    auth.login_limit._hits.clear()
    auth.register_limit._hits.clear()
    with TestClient(main.app) as c:
        yield c


def register(client, name="sam"):
    return client.post("/api/auth/register", json={"username": name, "password": PASSWORD})


def test_score_grid_is_a_distribution_and_favours_the_stronger_side():
    grid = score_grid(2.2, 0.8, -0.05)
    assert sum(map(sum, grid)) == pytest.approx(1)
    home, draw, away = outcome_probabilities(grid)
    assert home + draw + away == pytest.approx(1)
    assert home > draw > away


def test_predict(client):
    table = client.get("/api/table").json()
    best, worst = (f(table, key=lambda r: r["attack"] + r["defence"])["team"] for f in (max, min))
    body = client.get("/api/predict", params={"home": best, "away": worst}).json()
    assert sum(body["probabilities"]) == pytest.approx(1)
    assert body["probabilities"][0] > 0.6
    assert client.get("/api/predict", params={"home": best, "away": best}).status_code == 422
    assert client.get("/api/predict", params={"home": best, "away": "Nobody"}).status_code == 404


def test_table_matches_the_real_2024_25_final_standings():
    league = League()
    league.matches = [m for m in league.all_matches if m["season"] == 2024]
    league.teams = sorted({m["home"] for m in league.matches})
    table = league._table()
    assert (table[0]["team"], table[0]["points"]) == ("Liverpool", 84)
    assert (table[-1]["team"], table[-1]["points"]) == ("Southampton", 12)


def test_account_lifecycle(client):
    assert client.get("/api/auth/me").json() == {"username": None}
    response = register(client, "Sam")
    assert response.status_code == 201
    assert "HttpOnly" in response.headers["set-cookie"] and "SameSite=lax" in response.headers["set-cookie"]
    assert client.get("/api/auth/me").json() == {"username": "Sam"}
    assert register(client, "sam").status_code == 409

    token = client.cookies["session"]
    client.post("/api/auth/logout")
    client.cookies.set("session", token)  # a stolen cookie is useless after signing out
    assert client.get("/api/auth/me").json() == {"username": None}
    client.cookies.clear()

    assert client.post("/api/auth/login", json={"username": "SAM", "password": PASSWORD}).status_code == 200
    assert client.post("/api/auth/delete-account", json={"password": "wrong"}).status_code == 403
    assert client.post("/api/auth/delete-account", json={"password": PASSWORD}).status_code == 204
    assert client.post("/api/auth/login", json={"username": "sam", "password": PASSWORD}).status_code == 401


def test_secrets_are_not_stored_in_plain_text(client):
    register(client)
    with main.app.state.engine.connect() as db:
        stored = str(db.exec_driver_sql("SELECT * FROM users").all() + db.exec_driver_sql("SELECT * FROM sessions").all())
    assert PASSWORD not in stored and client.cookies["session"] not in stored


def test_repeated_wrong_passwords_are_blocked(client):
    register(client)
    codes = [client.post("/api/auth/login", json={"username": "sam", "password": "wrong password"}).status_code
             for _ in range(11)]
    assert codes == [401] * 10 + [429]


def test_posts_from_other_sites_are_rejected(client):
    response = client.post("/api/auth/logout", headers={"origin": "https://evil.example"})
    assert response.status_code == 403


def test_challenge_saves_each_pick_once(client):
    guest = client.get("/api/challenge").json()
    assert guest["record"] is None and "score" not in guest["match"]
    register(client)
    match_id = guest["match"]["id"]
    first = client.post("/api/challenge", json={"match_id": match_id, "pick": 0}).json()
    assert first["record"]["played"] == 1
    assert client.post("/api/challenge", json={"match_id": match_id, "pick": 1}).status_code == 409


def test_leaderboard_needs_a_minimum_number_of_picks(client):
    register(client)
    for i in main.league.challenge_ids[:9]:
        client.post("/api/challenge", json={"match_id": i, "pick": 0})
    assert client.get("/api/leaderboard").json()["rows"] == []
    client.post("/api/challenge", json={"match_id": main.league.challenge_ids[9], "pick": 0})
    assert client.get("/api/leaderboard").json()["rows"][0]["played"] == 10
