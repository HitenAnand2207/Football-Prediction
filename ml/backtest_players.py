"""Check player predictions against what happened, and refresh the bundled player snapshots.

    python -m ml.backtest_players

For each gameweek, players are rated only on earlier gameweeks. Smoothing settings in
backend/players.py were chosen on gameweeks 5-8, so scoring starts at gameweek 9.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, datetime, timezone

import numpy as np

from backend import fpl
from backend.http import get
from backend.laliga import LaLiga
from backend.players import WINDOW, expected_minutes, player_chances, position_rates
from backend.scoring import expected_goals
from ml.data import load_matches
from ml.model import Params, fit
from ml.train import ARTIFACT, ROOT

FIRST = 9
LABELS = {"score": "goals_scored", "assist": "assists", "booked": "yellow_cards"}
EDGES = (0, 0.05, 0.1, 0.2, 0.3, 1.01)


def log_loss(p, hit) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(hit, np.log(p), np.log(1 - p))))


def forecasts(bootstrap, fixtures, weeks, params, gameweeks):
    """Yield (kind, our chance, position-average chance, happened) for everyone who played."""
    matches = load_matches()
    teams = {t["id"]: fpl.NAMES.get(t["name"], t["name"]) for t in bootstrap["teams"]}
    info = {p["id"]: p for p in bootstrap["elements"]}
    by_id = {f["id"]: f for f in fixtures}
    fits = {}
    for week in gameweeks:
        history = defaultdict(list)
        for w in range(1, week):
            for e in weeks[w]["elements"]:
                history[e["id"]].append(e["stats"])
        past = {
            i: {"pos": info[i]["element_type"], "minutes": sum(s["minutes"] for s in h),
                "xg": sum(float(s["expected_goals"]) for s in h), "xa": sum(float(s["expected_assists"]) for s in h),
                "yellows": sum(s["yellow_cards"] for s in h),
                "expected_minutes": expected_minutes([s["minutes"] for s in h[-WINDOW:]])}
            for i, h in history.items() if i in info
        }
        league = position_rates(past.values())
        stats = [s for h in history.values() for s in h]
        assists_per_goal = sum(s["assists"] for s in stats) / sum(s["goals_scored"] for s in stats)

        sides = defaultdict(list)
        for e in weeks[week]["elements"]:
            if e["stats"]["minutes"] and len(e["explain"]) == 1 and e["id"] in past:
                sides[(e["explain"][0]["fixture"], info[e["id"]]["team"])].append(e)
        for (fixture_id, team), played in sides.items():
            f = by_id[fixture_id]
            if team not in (f["team_h"], f["team_a"]):
                continue  # has changed club since
            day = date.fromisoformat(f["kickoff_time"][:10])
            if day not in fits:
                fits[day] = asdict(fit([m for m in matches if m.date < day], day, params))
            goals = expected_goals(fits[day], teams[f["team_h"]], teams[f["team_a"]])[team != f["team_h"]]
            squad = [past[e["id"]] for e in played]
            for e, p, c in zip(played, squad, player_chances(squad, goals, league, assists_per_goal)):
                average, share = league[p["pos"]], p["expected_minutes"] / 90
                base = {"score": average["xg"], "assist": average["xa"] * assists_per_goal, "booked": average["yellows"]}
                for kind, stat in LABELS.items():
                    yield kind, c[kind], 1 - math.exp(-base[kind] * share), e["stats"][stat] > 0


def main() -> None:
    bootstrap = json.loads(get(f"{fpl.BASE}/bootstrap-static/"))
    fixtures = json.loads(get(f"{fpl.BASE}/fixtures/"))
    done = fpl.finished_gameweeks(bootstrap)
    with ThreadPoolExecutor(4) as pool:
        weeks = dict(zip(done, pool.map(lambda w: json.loads(get(f"{fpl.BASE}/event/{w}/live/")), done)))

    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    rows = defaultdict(list)
    for kind, *values in forecasts(bootstrap, fixtures, weeks, Params(**artifact["params"]), done[FIRST - 1:]):
        rows[kind].append(values)
    report = {"from_week": FIRST, "to_week": done[-1], "kinds": {}}
    for kind, values in rows.items():
        ours, base, hit = np.array(values, float).T
        bins = [(ours >= lo) & (ours < hi) for lo, hi in zip(EDGES, EDGES[1:])]
        report["kinds"][kind] = {
            "forecasts": len(ours), "log_loss": log_loss(ours, hit > 0), "baseline_log_loss": log_loss(base, hit > 0),
            "calibration": [{"predicted": float(ours[b].mean()), "observed": float(hit[b].mean()), "count": int(b.sum())}
                            for b in bins if b.sum() >= 30],
        }
        r = report["kinds"][kind]
        print(f"{kind:<7} {r['forecasts']} forecasts  log loss {r['log_loss']:.4f}  position average {r['baseline_log_loss']:.4f}")
        print("   ", "  ".join(f"{c['predicted']:.0%}->{c['observed']:.0%}" for c in r["calibration"]))

    artifact["evaluation"]["players"] = report
    ARTIFACT.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    data = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fpl.snapshot(bootstrap, fixtures, weeks)}
    (ROOT / "artifacts" / "players.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    refresh_laliga()


def refresh_laliga() -> None:
    if not LaLiga.snapshot.exists():
        LaLiga.snapshot.write_text('{"updated": "", "players": [], "fixtures": []}', encoding="utf-8")
    spain = LaLiga()
    spain.load_players()
    spain.load_squads()
    data = {"updated": spain.updated, "players": spain.players, "fixtures": spain.fixtures}
    LaLiga.snapshot.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
