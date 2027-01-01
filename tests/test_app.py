import pytest
from fastapi.testclient import TestClient

from backend import fpl, main, news
from backend.league import League
from backend.live import Live, season_code
from backend.players import likely_eleven, player_chances
from backend.scoring import outcome_probabilities, score_grid


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(Live, "refresh_soon", lambda self: None)  # tests never touch the network
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def pair(client):
    table = client.get("/api/table").json()
    return tuple(f(table, key=lambda r: r["attack"] + r["defence"])["team"] for f in (max, min))


def player(pos=4, xg=5.0, minutes=900, expected=80, **extra):
    return {"pos": pos, "minutes": minutes, "xg": xg, "xa": 1.0, "yellows": 2, "expected_minutes": expected, **extra}


LEAGUE = {p: {"xg": 0.1, "xa": 0.1, "yellows": 0.15} for p in (1, 2, 3, 4)}


def test_score_grid_is_a_distribution_and_favours_the_stronger_side():
    grid = score_grid(2.2, 0.8, -0.05)
    assert sum(map(sum, grid)) == pytest.approx(1)
    home, draw, away = outcome_probabilities(grid)
    assert home + draw + away == pytest.approx(1)
    assert home > draw > away


def test_player_chances_follow_quality_minutes_and_team_goals():
    star, average, sub = player(xg=9.0), player(xg=2.0), player(xg=9.0, expected=10)
    chances = [c["score"] for c in player_chances([star, average, sub], 2.0, LEAGUE, 0.8)]
    assert chances[0] > chances[1] > 0 and chances[0] > chances[2]
    assert player_chances([star, average, sub], 0.5, LEAGUE, 0.8)[0]["score"] < chances[0]


def test_eleven_has_a_legal_shape():
    squad = [player(pos=p, expected=m, id=i) for i, (p, m) in enumerate(
        [(1, 90), (1, 5)] + [(2, 85)] * 7 + [(3, 60)] * 5 + [(4, 30)] * 3)]
    shape = [sum(p["pos"] == pos for p in likely_eleven(squad)) for pos in (1, 2, 3, 4)]
    assert sum(shape) == 11 and shape[0] == 1 and 3 <= shape[1] <= 5 and shape[2] >= 2 and shape[3] >= 1


def test_predict(client, pair):
    best, worst = pair
    body = client.get("/api/predict", params={"home": best, "away": worst}).json()
    assert sum(body["probabilities"]) == pytest.approx(1)
    assert body["probabilities"][0] > 0.6
    squad = body["squads"]["home"]["players"]
    assert sum(p["likely_starter"] for p in squad) == 11
    assert all(0 <= v < 1 for p in squad for v in p["chances"].values())
    assert client.get("/api/predict", params={"home": best, "away": best}).status_code == 422
    assert client.get("/api/predict", params={"home": best, "away": "Nobody"}).status_code == 404


def test_unavailable_players_are_never_suggested(client, pair, monkeypatch):
    params = {"home": pair[0], "away": pair[1]}
    top = client.get("/api/predict", params=params).json()["squads"]["home"]["players"][0]["name"]
    changed = [{**p, "chance": 0.0} if p["name"] == top and p["team"] == pair[0] else p for p in main.live.players]
    monkeypatch.setattr(main.live, "players", changed)
    squad = client.get("/api/predict", params=params).json()["squads"]["home"]
    assert top not in [p["name"] for p in squad["players"]]
    assert top in [p["name"] for p in squad["missing"]]


def test_every_player_team_has_results_and_news_feeds():
    teams = {p["team"] for p in main.live.players}
    assert teams == set(main.live.league.teams)
    assert teams <= set(news.FEEDS)


def test_news_keeps_only_links_to_the_publisher():
    xml = b"""<rss><channel>
      <item><title>Good</title><link>https://www.bbc.co.uk/sport/1?x=1</link><pubDate>Thu, 24 Dec 2026 09:00:00 GMT</pubDate></item>
      <item><title>Bad</title><link>javascript:alert(1)</link><pubDate>Thu, 24 Dec 2026 09:00:00 GMT</pubDate></item>
    </channel></rss>"""
    assert [(i["title"], i["link"]) for i in news.parse(xml, "BBC Sport", "https://www.bbc.co.uk/")] == [
        ("Good", "https://www.bbc.co.uk/sport/1")]


def test_a_failed_refresh_keeps_the_last_good_data(monkeypatch):
    def down(*_):
        raise OSError("offline")
    monkeypatch.setattr("backend.live.get", down)
    live = Live()
    before = live.players
    live._lock.acquire()
    live._refresh()
    assert live.players is before and live.league.teams


def fixture(minutes_ago, **extra):
    from datetime import datetime, timedelta, timezone
    kickoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"code": 1, "event": 17, "kickoff_time": kickoff, "team_h": 1, "team_a": 2, "started": True, "finished": False,
            "finished_provisional": False, "minutes": 30, "team_h_score": 2, "team_a_score": 0, "stats": [
                {"identifier": "goals_scored", "h": [{"element": 10, "value": 1}], "a": []},
                {"identifier": "own_goals", "h": [], "a": [{"element": 20, "value": 1}]}], **extra}


CLUBS, PEOPLE = {1: "Arsenal", 2: "Chelsea"}, {10: "Saka", 20: "James"}


def test_own_goals_count_for_the_other_side():
    match, = fpl.matches([fixture(30), fixture(0, kickoff_time=None)], CLUBS, PEOPLE)
    assert match["state"] == "live" and match["score"] == [2, 0]
    assert [(g["name"], g["own"]) for g in match["scorers"][0]] == [("Saka", False), ("James", True)]
    assert match["scorers"][1] == []


def test_an_older_copy_never_moves_a_score_backwards():
    now, = fpl.matches([fixture(30)], CLUBS, PEOPLE)
    stale, = fpl.matches([fixture(30, minutes=20, team_h_score=1)], CLUBS, PEOPLE)
    ruled_out, = fpl.matches([fixture(30, minutes=32, team_h_score=1)], CLUBS, PEOPLE)
    assert fpl.merge([now], [stale]) == [now]
    assert fpl.merge([now], [ruled_out]) == [ruled_out]


def test_live_scores_are_fetched_once_a_minute_and_only_during_matches(client, monkeypatch):
    import json
    calls = []
    monkeypatch.setattr("backend.live.get", lambda url: calls.append(url) or json.dumps([fixture(30)]))
    monkeypatch.setattr(main.live, "_names", (CLUBS, PEOPLE))
    monkeypatch.setattr(main.live, "_scores_due", 0.0)
    monkeypatch.setattr(main.live, "fixtures", fpl.matches([fixture(-60, started=False)], CLUBS, PEOPLE))
    assert client.get("/api/live").json() == [] and not calls
    monkeypatch.setattr(main.live, "fixtures", fpl.matches([fixture(5, started=False)], CLUBS, PEOPLE))
    assert client.get("/api/live").json()[0]["score"] == [2, 0]
    team = client.get("/api/team", params={"team": "Chelsea"}).json()
    assert team["played"][0]["state"] == "live" and team["next"] == []
    assert len(calls) == 1
    assert client.get("/api/team", params={"team": "Nobody"}).status_code == 404


def squad_week(starters=11, matches=1):
    """Fourteen players a side: the first `starters` started, number 12 came on, and number 1 went off early."""
    players = [{"id": side * 100 + n, "name": f"P{n}", "team": team, "pos": 1 if n == 1 else 3}
               for side, team in enumerate(("Arsenal", "Chelsea")) for n in range(1, 15)]
    blank = dict.fromkeys(("goals_scored", "assists", "own_goals", "yellow_cards", "red_cards"), 0)
    week = {"elements": [{"id": p["id"], "explain": [{}] * matches, "stats": {
        **blank, "starts": int(n <= starters), "minutes": 40 if n == 1 else 60 if n <= starters else 20 if n == 12 else 0}}
        for p in players for n in [p["id"] % 100]]}
    return week, players


def test_real_lineup_has_starters_and_substitutes():
    week, players = squad_week()
    home, away = fpl.lineup(week, "Arsenal", "Chelsea", players)
    assert [sum(p["started"] for p in side) for side in (home, away)] == [11, 11]
    assert [p["name"] for p in home if not p["started"]] == ["P12"]
    assert [p["name"] for p in home if p["off"]] == ["P1"]


def test_real_lineup_is_withheld_until_it_is_certain(client, monkeypatch):
    assert fpl.lineup(squad_week(starters=10)[0], "Arsenal", "Chelsea", squad_week()[1]) is None
    assert fpl.lineup(squad_week(matches=2)[0], "Arsenal", "Chelsea", squad_week()[1]) is None
    monkeypatch.setattr(main.live, "fixtures", fpl.matches([fixture(-60, started=False)], CLUBS, PEOPLE))
    assert client.get("/api/lineup", params={"home": "Arsenal", "away": "Chelsea"}).json() is None


def test_season_code():
    from datetime import date
    assert (season_code(date(2026, 12, 24)), season_code(date(2027, 5, 1))) == ("2627", "2627")


def test_table_matches_the_real_2024_25_final_standings():
    league = League()
    table = League(matches=[m for m in league.all_matches if m["season"] == 2024]).table
    assert (table[0]["team"], table[0]["points"]) == ("Liverpool", 84)
    assert (table[-1]["team"], table[-1]["points"]) == ("Southampton", 12)


def test_challenge_hides_the_result_until_a_pick_is_made(client):
    match = client.get("/api/challenge").json()
    assert "score" not in match
    outcome = client.get(f"/api/challenge/{match['id']}", params={"pick": 0}).json()
    assert outcome["correct"] == (outcome["result"] == 0)


def test_other_sites_cannot_read_the_api_and_it_has_no_guide(client):
    assert "access-control-allow-origin" not in client.get("/api/meta", headers={"origin": "https://example.org"}).headers
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert "swagger" not in client.get(path).text.lower() and '"paths"' not in client.get(path).text


def test_home_has_every_league_and_goal_chances_make_sense(client, pair):
    body = client.get("/api/home").json()
    assert len(body["leagues"]) == 5 and all(0.4 < x["accuracy"] < 0.7 for x in body["leagues"])
    p = client.get("/api/predict", params={"home": pair[0], "away": pair[1]}).json()
    assert p["goals_over"] == sorted(p["goals_over"], reverse=True)
    assert sum(p["first_goal"]) == pytest.approx(p["goals_over"][0])
    assert p["win_by_two"][0] < p["probabilities"][0] and p["clean_sheet"][0] > p["clean_sheet"][1]
