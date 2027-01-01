"""Play the rest of the season thousands of times to see how the table could finish."""
from __future__ import annotations

import numpy as np

from backend.scoring import expected_goals

RUNS, BATCH = 10_000, 1_000


def remaining(teams: list[str], matches: list[dict]) -> list[tuple[int, int]]:
    """Everyone hosts everyone once, so whatever hasn't been played is still to come."""
    index = {t: i for i, t in enumerate(teams)}
    played = {(index[m["home"]], index[m["away"]]) for m in matches}
    return [(h, a) for h in range(len(teams)) for a in range(len(teams)) if h != a and (h, a) not in played]


def simulate(model: dict, table: list[dict], matches: list[dict], runs: int = RUNS) -> np.ndarray:
    """chances[i][p] = how often table[i]'s team finished in position p, plus the average points in the last column.

    Level teams are split by goal difference, then goals scored. Spain and Italy look at head-to-head results first,
    which is left out. Letting each team's rating wander a little between runs was tested, and made the chances worse.
    """
    teams = [r["team"] for r in table]
    left = remaining(teams, matches)
    n, rng = len(teams), np.random.default_rng(1)  # a fixed seed, so reloading the page doesn't move the numbers
    home, away = (np.array([m[side] for m in left], int) for side in (0, 1))
    rates = np.array([expected_goals(model, teams[h], teams[a]) for h, a in left]).reshape(-1, 2)
    points, scored, conceded = (np.array([r[k] for r in table], float) for k in ("points", "gf", "ga"))
    difference = scored - conceded
    at_home, on_the_road = np.eye(n)[home].reshape(-1, n), np.eye(n)[away].reshape(-1, n)
    finishes, total = np.zeros((n, n)), np.zeros(n)
    for _ in range(runs // BATCH):
        hg, ag = (rng.poisson(rates[:, side], (BATCH, len(left))) for side in (0, 1))
        draw = hg == ag
        pts = points + (3 * (hg > ag) + draw) @ at_home + (3 * (ag > hg) + draw) @ on_the_road
        gd = difference + (hg - ag) @ at_home + (ag - hg) @ on_the_road
        gf = scored + hg @ at_home + ag @ on_the_road
        order = np.argsort(-(pts * 1e6 + gd * 1e3 + gf + rng.random((BATCH, n)) / 2), axis=1)
        for position in range(n):
            finishes[:, position] += np.bincount(order[:, position], minlength=n)
        total += pts.sum(0)
    done = runs // BATCH * BATCH
    return np.column_stack([finishes / done, total / done])


def projection(model: dict, table: list[dict], matches: list[dict], relegated: int) -> list[dict]:
    """Chances of finishing first, in the top four and in the relegation places, most likely champion first."""
    result = simulate(model, table, matches)
    rows = [{"team": r["team"], "position": r["position"], "points": round(float(c[-1]), 1), "title": round(float(c[0]), 4),
             "top_four": round(float(c[:4].sum()), 4), "relegated": round(float(c[-1 - relegated:-1].sum()), 4),
             "finishes": [round(float(x), 4) for x in c[:-1]]} for r, c in zip(table, result)]
    return sorted(rows, key=lambda r: -r["points"])
