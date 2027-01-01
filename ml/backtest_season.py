"""Check the season simulator on past seasons, and write artifacts/season.json for the site.

    python -m ml.backtest_season

Stops every finished season at three dates, simulates the rest, and compares the chances with the real final table.
Only 2024/25 and 2025/26 are used, because the match model's settings were chosen on earlier ones.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date

import numpy as np

from backend.league import League
from backend.season import simulate
from ml.data import DATA_DIR, DIVISIONS, load_matches, match_dict
from ml.model import Params, fit
from ml.train import ROOT

RELEGATED = {"bundesliga": 2, "ligue1": 2}
OUT = ROOT / "artifacts" / "season.json"


def one(job: tuple[str, int, tuple[int, int]]) -> tuple[list, list]:
    """[(chance, happened), ...] for one league, season and stopping date, and the same if the table never changed."""
    code, season, (month, day) = job
    path = ROOT / "artifacts" / ("model.json" if code == "pl" else f"{code}.json")
    everything = load_matches(DATA_DIR if code == "pl" else DATA_DIR / code)
    stop = date(season + (month < 7), month, day)
    past = [m for m in everything if m.date < stop]
    params = Params(**json.loads(path.read_text(encoding="utf-8"))["params"])
    model = asdict(fit(past, stop, params))
    now = League(matches=[match_dict(m) for m in past], model=model, artifact=path)
    final = League(matches=[match_dict(m) for m in everything if m.season == season], model=model, artifact=path)
    place = {r["team"]: r["position"] - 1 for r in final.table}
    n, down = len(place), RELEGATED.get(code, 3)
    zones = (slice(0, 1), slice(0, 4), slice(n - down, n))

    def pairs(chances) -> list[tuple[float, bool]]:
        return [(float(c[z].sum()), place[r["team"]] in range(n)[z]) for r, c in zip(now.table, chances) for z in zones]

    return pairs(simulate(model, now.table, now.matches)[:, :-1]), pairs(np.eye(n))


def log_loss(pairs) -> float:
    p, hit = np.array([p for p, _ in pairs]), np.array([h for _, h in pairs])
    p = np.clip(p, 0.001, 0.999)
    return float(-np.mean(np.where(hit, np.log(p), np.log(1 - p))))


def main() -> None:
    jobs = [(code, season, stop) for code in DIVISIONS for season in (2024, 2025) for stop in ((11, 15), (1, 15), (3, 15))]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(one, jobs))
    ours, stays = ([x for r in results for x in r[i]] for i in (0, 1))
    p, hit = np.array([p for p, _ in ours]), np.array([h for _, h in ours], int)
    bins = []
    for lo, hi in zip((0, 0.05, 0.25, 0.5, 0.75, 0.95), (0.05, 0.25, 0.5, 0.75, 0.95, 1.01)):
        mask = (p >= lo) & (p < hi)
        bins.append({"predicted": float(p[mask].mean()), "observed": float(hit[mask].mean()), "count": int(mask.sum())})
        print(f"  said {bins[-1]['predicted']:.0%}, happened {bins[-1]['observed']:.0%}, {bins[-1]['count']} forecasts")
    report = {"tables": len(results), "forecasts": len(ours), "log_loss": log_loss(ours),
              "stays_log_loss": log_loss(stays), "calibration": bins}
    print(report["log_loss"], "against", report["stays_log_loss"], "for assuming today's table is final")
    OUT.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
