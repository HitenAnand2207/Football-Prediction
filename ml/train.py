"""Backtest the model forward in time, fit it on all matches, write artifacts/model.json.

    python -m ml.train

Hyperparameters are chosen on an early block of matches and scored on a later one,
so the reported numbers come from matches that influenced nothing.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import timedelta
from itertools import groupby, product
from pathlib import Path

import numpy as np

from backend.scoring import expected_goals, outcome_probabilities, score_grid
from ml.data import Match, load_matches
from ml.model import Params, fit

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "artifacts" / "model.json"
LEGACY = ROOT / "ml" / "legacy_benchmark.json"
WARMUP = 80     # matches needed before the first prediction
TUNE = 100      # matches used to choose hyperparameters


def walk_forward(matches: list[Match], start: int, stop: int, params: Params) -> dict[str, list[float]]:
    """Predict each match using only matches played on earlier days."""
    predictions = {}
    for day, group in groupby(matches[start:stop], key=lambda m: m.date):
        past = [m for m in matches if m.date < day]
        model = asdict(fit(past, day, params))
        for m in group:
            lh, la = expected_goals(model, m.home, m.away)
            predictions[m.id] = outcome_probabilities(score_grid(lh, la, model["rho"]))
    return predictions


def bookmaker(m: Match) -> list[float]:
    inverse = [1 / o for o in m.odds]
    return [p / sum(inverse) for p in inverse]


def metrics(probs, results) -> dict[str, float]:
    p, y = np.asarray(probs), np.asarray(results)
    onehot = np.eye(3)[y]
    cumulative = np.cumsum(p - onehot, axis=1)[:, :2]
    return {
        "accuracy": float((p.argmax(1) == y).mean()),
        "log_loss": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()),
        "rps": float((cumulative**2).sum(1).mean() / 2),
    }


def calibration(probs, results, edges=(0, 0.15, 0.25, 0.35, 0.5, 0.65, 1.0001)) -> list[dict]:
    """Every home/draw/away probability counts as one forecast."""
    p = np.asarray(probs).ravel()
    hit = np.eye(3)[np.asarray(results)].ravel()
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (p >= lo) & (p < hi)
        if mask.sum() >= 10:
            bins.append({"predicted": float(p[mask].mean()), "observed": float(hit[mask].mean()),
                         "count": int(mask.sum())})
    return bins


def main() -> None:
    matches = load_matches()
    # Always score on the most recent season's later matches.
    first = next(i for i, m in enumerate(matches) if m.season == matches[-1].season)
    start = first + WARMUP if first == 0 else first
    test_start = start + TUNE
    if len(matches) - test_start < 50:
        raise SystemExit("Not enough matches in the latest season to evaluate. Keep the previous season's data.")
    # Never split one day between tuning and testing.
    while matches[test_start].date == matches[test_start - 1].date:
        test_start += 1

    tune_results = [m.result for m in matches[start:test_start]]
    best = min(
        (Params(r, h, s) for r, h, s in product((3, 6, 12), (120, 240, 480), (0.0, 0.5, 0.8))),
        key=lambda q: metrics(list(walk_forward(matches, start, test_start, q).values()), tune_results)["log_loss"],
    )
    print("Chosen on tuning block:", best)

    backtest = walk_forward(matches, start, len(matches), best)
    test = matches[test_start:]
    results = [m.result for m in test]
    ours = [backtest[m.id] for m in test]
    earlier = np.bincount([m.result for m in matches[:test_start]], minlength=3) / test_start

    rows = [{"name": "This model", "kind": "model", **metrics(ours, results)}]
    if all(m.odds for m in test):
        rows.append({"name": "Bookmaker closing odds", "kind": "market",
                     **metrics([bookmaker(m) for m in test], results)})
    if LEGACY.exists():
        legacy = json.loads(LEGACY.read_text())
        if all(m.id in legacy for m in test):
            rows.append({"name": "Previous XGBoost version", "kind": "legacy",
                         **metrics([legacy[m.id] for m in test], results)})
    rows.append({"name": "Always the average result", "kind": "baseline",
                 **metrics([earlier] * len(test), results)})
    for row in rows:
        print(f"{row['name']:<28} acc {row['accuracy']:.1%}  log loss {row['log_loss']:.4f}  rps {row['rps']:.4f}")

    final = fit(matches, matches[-1].date + timedelta(days=1), best)
    artifact = {
        "params": asdict(best),
        "model": asdict(final),
        "matches": [
            {"id": m.id, "date": m.date.isoformat(), "season": m.season, "home": m.home, "away": m.away,
             "hg": m.hg, "ag": m.ag, "hst": m.hst, "ast": m.ast}
            for m in matches
        ],
        "backtest": {k: [round(x, 4) for x in v] for k, v in backtest.items()},
        "evaluation": {
            "matches": len(test), "from": test[0].date.isoformat(), "to": test[-1].date.isoformat(),
            "tuned_on": test_start - start, "rows": rows, "calibration": calibration(ours, results),
        },
    }
    ARTIFACT.parent.mkdir(exist_ok=True)
    ARTIFACT.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    print("Wrote", ARTIFACT.relative_to(ROOT))


if __name__ == "__main__":
    main()
