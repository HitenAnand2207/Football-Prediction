import json
import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient

from backend import espn, fpl, main, news
from backend.leagues import LEAGUES
from backend.live import Live


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(Live, "refresh_soon", lambda self: None)
    with TestClient(main.app) as c:
        yield c


def event(state="post", completed=True, details=()):
    def side(where, id, name, score):
        return {"homeAway": where, "team": {"id": id, "displayName": name}, "score": score}
    return {"id": "7", "date": "2026-12-20T13:00Z", "status": {"clock": 5400.0, "type": {"state": state, "completed": completed}},
            "competitions": [{"competitors": [side("home", "1", "Alavés", "3"), side("away", "2", "Barcelona", "0")], "details": list(details)}]}


def goal(name, own=False, scoring=True):
    return {"scoringPlay": scoring, "ownGoal": own, "team": {"id": "1"}, "athletesInvolved": [{"shortName": name}]}


def test_espn_matches_have_the_shape_the_app_uses():
    match, = espn.matches([event(details=[goal("A"), goal("A"), goal("B", own=True), goal("C", scoring=False)])])
    assert (match["home"], match["kickoff"], match["week"], match["minute"]) == ("Alaves", "2026-12-20T13:00:00Z", "20261220", 90)
    assert match["state"] == "finished" and match["score"] == [3, 0]
    assert match["scorers"] == [[{"name": "A", "goals": 2, "own": False}, {"name": "B", "goals": 1, "own": True}], []]
    assert espn.matches([event(completed=False)]) == []  # postponed
    assert "score" not in espn.matches([event("pre", False)])[0]


def test_every_league_is_served_and_kept_apart(client):
    for code, size in (("pl", 20), ("laliga", 20), ("seriea", 20), ("bundesliga", 18), ("ligue1", 18)):
        q = {"league": code}
        teams = set(client.get("/api/meta", params=q).json()["teams"])
        assert client.get("/api/meta", params=q).json()["name"] == LEAGUES[code].name and len(teams) == size
        assert {r["team"] for r in client.get("/api/table", params=q).json()} == teams
        assert {p["team"] for p in client.get("/api/players", params=q).json()} == teams <= set(news.FEEDS)
        match = client.get("/api/challenge", params=q).json()
        assert match["home"] in teams
        assert client.get(f"/api/challenge/{match['id']}", params={"pick": 0}).status_code == 200
    everyone = [t for live in LEAGUES.values() for t in live.league.teams]
    assert len(everyone) == len(set(everyone))
    assert client.get("/api/meta", params={"league": "nope"}).status_code == 422
    assert client.get("/api/predict", params={"home": "Arsenal", "away": "Barcelona"}).status_code == 422


def test_la_liga_has_match_chances_but_never_invents_player_chances(client):
    body = client.get("/api/predict", params={"home": "Barcelona", "away": "Elche"}).json()
    assert sum(body["probabilities"]) == pytest.approx(1) and body["probabilities"][0] > 0.5
    assert body["squads"]["home"]["players"] == []
    assert all(p["chances"] is None for p in client.get("/api/players", params={"league": "laliga"}).json())


def test_player_history_is_newest_first_cached_and_only_for_known_players(client, monkeypatch):
    def played(day):
        return {"kickoff_time": day, "opponent_team": 2, "was_home": True, "team_h_score": 1, "team_a_score": 0, "minutes": 90,
                "goals_scored": 1, "assists": 0, "yellow_cards": 0, "red_cards": 0, "expected_goals": "0.40"}
    calls = []
    summary = {"history": [played("2026-12-01"), played("2026-12-08"), {**played("2026-12-15"), "team_h_score": None}]}
    monkeypatch.setattr(main, "get", lambda url: calls.append(url) or json.dumps(summary))
    monkeypatch.setattr(main.live, "_names", ({2: "Chelsea"}, {}))
    monkeypatch.setattr(main, "_histories", {})
    known = main.live.players[0]["id"]
    for _ in range(2):
        assert [m["kickoff"] for m in client.get(f"/api/player/{known}").json()] == ["2026-12-08", "2026-12-01"]
    assert len(calls) == 1
    assert client.get("/api/player/99999999").status_code == 404


def test_page_heads_describe_the_match_and_escape_the_address():
    head = main.page_head("predict", {"home": "Barcelona", "away": "Elche"})
    assert "Barcelona v Elche prediction" in head and "%" in head
    assert "Nott&#x27;m Forest v" in main.page_head("predict", {"home": "Nott'm Forest", "away": "Arsenal"})
    bad = main.page_head("predict", {"home": "<script>", "away": "x"})
    assert "<script" not in bad
    assert "La Liga table" in main.page_head("table", {"league": "laliga"})


def test_sitemap_is_valid_xml(client):
    assert len(ET.fromstring(client.get("/sitemap.xml").content)) >= 13
    assert "Sitemap:" in client.get("/robots.txt").text
