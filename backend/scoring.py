"""Turn a fitted model into match probabilities. Pure Python: used by the API and by training."""
from __future__ import annotations

import math

MAX_GOALS = 10


def expected_goals(model, home: str, away: str) -> tuple[float, float]:
    """`model` is a dict with base, home_adv, attack and defence. Teams it has not seen are treated as promoted."""
    attack, defence, new = model["attack"], model["defence"], model["newcomer"]
    lh = model["base"] + model["home_adv"] + attack.get(home, new) - defence.get(away, new)
    la = model["base"] + attack.get(away, new) - defence.get(home, new)
    return math.exp(lh), math.exp(la)


def score_grid(lh: float, la: float, rho: float) -> list[list[float]]:
    """grid[h][a] = probability of the exact score h-a."""
    def poisson(rate):
        return [math.exp(-rate) * rate**g / math.factorial(g) for g in range(MAX_GOALS + 1)]

    ph, pa = poisson(lh), poisson(la)
    grid = [[x * y for y in pa] for x in ph]
    grid[0][0] *= max(1 - lh * la * rho, 0)
    grid[0][1] *= max(1 + lh * rho, 0)
    grid[1][0] *= max(1 + la * rho, 0)
    grid[1][1] *= max(1 - rho, 0)
    total = sum(map(sum, grid))
    return [[p / total for p in row] for row in grid]


def outcome_probabilities(grid) -> list[float]:
    """[home win, draw, away win]"""
    out = [0.0, 0.0, 0.0]
    for h, row in enumerate(grid):
        for a, p in enumerate(row):
            out[0 if h > a else 1 if h == a else 2] += p
    return out
