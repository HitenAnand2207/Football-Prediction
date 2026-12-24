"""Dixon-Coles goals model, fitted with penalised, time-weighted Poisson regression.

    log(home goals) = base + home_advantage + attack[home] - defence[away]
    log(away goals) = base                  + attack[away] - defence[home]

Each side's "goals" are blended with a shots-on-target estimate, because a single
scoreline is a noisy measure of how well a team played. The ridge penalty shrinks
teams towards average, which matters when there are only a few matches each.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from ml.data import Match


@dataclass(frozen=True)
class Params:
    ridge: float = 6.0          # strength of shrinkage towards an average team
    half_life: float = 240.0    # days until a match counts half as much
    shot_weight: float = 0.5    # share of the target that comes from shots on target
    newcomer: float = 0.0       # how far below average promoted teams are assumed to start


@dataclass(frozen=True)
class Fit:
    base: float
    home_adv: float
    rho: float                  # Dixon-Coles low-score correction
    attack: dict[str, float]
    defence: dict[str, float]
    newcomer: float             # rating for a team with no matches yet


def _low_score_factor(lh, la, rho):
    """Multipliers for 0-0, 0-1, 1-0 and 1-1."""
    return 1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho


def fit(matches: list[Match], as_of: date, params: Params = Params()) -> Fit:
    teams = sorted({t for m in matches for t in (m.home, m.away)})
    index = {t: i for i, t in enumerate(teams)}
    n, k = len(matches), len(teams)
    home = np.array([index[m.home] for m in matches])
    away = np.array([index[m.away] for m in matches])
    hg = np.array([m.hg for m in matches], float)
    ag = np.array([m.ag for m in matches], float)
    hst = np.array([m.hst for m in matches], float)
    ast = np.array([m.ast for m in matches], float)
    weight = 0.5 ** (np.array([(as_of - m.date).days for m in matches]) / params.half_life)

    # Goals per shot on target, estimated only from the matches we may look at.
    conversion = (weight @ (hg + ag)) / max(weight @ (hst + ast), 1e-9)
    s = params.shot_weight
    y = np.concatenate([(1 - s) * hg + s * conversion * hst, (1 - s) * ag + s * conversion * ast])
    w = np.concatenate([weight, weight])

    # Columns: base, home advantage, attack x k, defence x k
    X = np.zeros((2 * n, 2 + 2 * k))
    rows = np.arange(n)
    X[:, 0] = 1
    X[:n, 1] = 1
    X[rows, 2 + home] = 1
    X[rows, 2 + k + away] = -1
    X[n + rows, 2 + away] = 1
    X[n + rows, 2 + k + home] = -1
    penalty = np.full(2 + 2 * k, params.ridge)
    penalty[:2] = 1e-6

    # Teams are shrunk towards average, except promoted ones, which start lower.
    season = as_of.year if as_of.month >= 7 else as_of.year - 1
    last_season = {t for m in matches if m.season == season - 1 for t in (m.home, m.away)}
    newcomer = -params.newcomer if last_season else 0.0
    prior = np.zeros(2 + 2 * k)
    for team, i in index.items():
        if last_season and team not in last_season:
            prior[[2 + i, 2 + k + i]] = newcomer

    beta = np.zeros(2 + 2 * k)
    beta[0] = math.log(max(np.average(y, weights=w), 0.1))
    for _ in range(50):  # Newton's method; the problem is convex
        mu = np.exp(np.clip(X @ beta, -5, 3))
        grad = X.T @ (w * (y - mu)) - penalty * (beta - prior)
        hess = (X * (w * mu)[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break

    mu = np.exp(X @ beta)
    lh, la = mu[:n], mu[n:]
    masks = [(hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)]

    def rho_loglik(rho: float) -> float:
        f00, f01, f10, f11 = _low_score_factor(lh, la, rho)
        total = 0.0
        for mask, factor in zip(masks, (f00, f01, f10, np.full(n, f11))):
            total += weight[mask] @ np.log(np.maximum(factor[mask], 1e-9))
        return float(total)

    rho = max(np.linspace(-0.2, 0.2, 81), key=rho_loglik)
    return Fit(
        float(beta[0]), float(beta[1]), float(rho),
        {t: float(beta[2 + i]) for t, i in index.items()},
        {t: float(beta[2 + k + i]) for t, i in index.items()},
        newcomer,
    )
