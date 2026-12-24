import pytest
from fastapi.testclient import TestClient

from backend import main, news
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


def test_other_sites_can_use_the_api(client):
    assert client.get("/api/meta", headers={"origin": "https://example.org"}).headers["access-control-allow-origin"] == "*"
