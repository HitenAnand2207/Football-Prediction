import pytest

from backend.league import League
from backend.season import projection, remaining, simulate

MODEL = {"base": 0.2, "home_adv": 0.2, "rho": 0, "newcomer": 0, "attack": {"A": 0.8, "B": 0, "C": -0.8}, "defence": {"A": 0.8, "B": 0, "C": -0.8}}


def row(team, points=0):
    return {"team": team, "position": 1, "points": points, "gf": 0, "ga": 0}


def test_chances_add_up_and_follow_strength():
    league = League()
    rows = projection(league.model, league.table, league.matches, 3)
    assert [sum(r[k] for r in rows) for k in ("title", "top_four", "relegated")] == pytest.approx([1, 4, 3], abs=0.01)
    assert all(sum(r["finishes"]) == pytest.approx(1, abs=0.01) for r in rows)
    a, b, c = simulate(MODEL, [row("A"), row("B"), row("C")], [])[:, 0]
    assert a > 0.8 > b > c


def test_a_finished_season_is_certain_and_keeps_its_points():
    teams = ["A", "B", "C"]
    played = [{"home": h, "away": a} for h in teams for a in teams if h != a]
    assert remaining(teams, played) == []
    result = simulate(MODEL, [row("C", 9), row("B", 4), row("A", 1)], played)
    assert result.tolist() == [[1, 0, 0, 9], [0, 1, 0, 4], [0, 0, 1, 1]]


def test_a_match_already_played_is_not_played_again():
    assert (0, 1) not in remaining(["A", "B"], [{"home": "A", "away": "B"}]) and (1, 0) in remaining(["A", "B"], [{"home": "A", "away": "B"}])
