"""Everything the API reads from artifacts/model.json, or from laliga.json and so on for the other leagues."""
from __future__ import annotations

import json
from pathlib import Path

from backend.scoring import expected_goals, outcome_probabilities, score_grid

ARTIFACT = Path(__file__).resolve().parent.parent / "artifacts" / "model.json"


def _result(match: dict) -> int:
    return 0 if match["hg"] > match["ag"] else 1 if match["hg"] == match["ag"] else 2


def _letter(match: dict, team: str) -> str:
    result = _result(match)
    if result == 1:
        return "D"
    return "W" if (result == 0) == (match["home"] == team) else "L"


class League:
    def __init__(self, matches: list[dict] | None = None, model: dict | None = None, artifact: Path = ARTIFACT):
        data = json.loads(artifact.read_text(encoding="utf-8"))
        self.backtest, self.evaluation, self.params = data["backtest"], data["evaluation"], data["params"]
        self.model = model or data["model"]
        self.all_matches = matches or data["matches"]
        self.season = self.all_matches[-1]["season"]
        self.matches = [m for m in self.all_matches if m["season"] == self.season]
        self.by_id = {m["id"]: m for m in self.all_matches}
        self.teams = sorted({t for m in self.matches for t in (m["home"], m["away"])})
        self.table = self._table()
        # Every match here was predicted before the model had seen it.
        self.challenge_ids = [m["id"] for m in self.matches if m["id"] in self.backtest]

    def meta(self) -> dict:
        return {"teams": self.teams, "season": f"{self.season}/{(self.season + 1) % 100:02d}",
                "through": self.matches[-1]["date"], "matches": len(self.all_matches)}

    def _team_matches(self, team: str, before: str | None = None) -> list[dict]:
        return [m for m in self.matches if team in (m["home"], m["away"]) and (before is None or m["date"] < before)]

    def form(self, team: str, before: str | None = None) -> list[dict]:
        """Last five results, oldest first."""
        return [
            {"result": _letter(m, team), "opponent": m["away"] if m["home"] == team else m["home"],
             "venue": "home" if m["home"] == team else "away", "score": f"{m['hg']}-{m['ag']}", "date": m["date"]}
            for m in self._team_matches(team, before)[-5:]
        ]

    def _table(self) -> list[dict]:
        rows = {t: {"team": t, "played": 0, "won": 0, "drawn": 0, "lost": 0, "gf": 0, "ga": 0, "points": 0}
                for t in self.teams}
        for m in self.matches:
            for team, scored, conceded in ((m["home"], m["hg"], m["ag"]), (m["away"], m["ag"], m["hg"])):
                row = rows[team]
                row["played"] += 1
                row["gf"] += scored
                row["ga"] += conceded
                letter = _letter(m, team)
                row[{"W": "won", "D": "drawn", "L": "lost"}[letter]] += 1
                row["points"] += {"W": 3, "D": 1, "L": 0}[letter]
        ordered = sorted(rows.values(), key=lambda r: (-r["points"], r["ga"] - r["gf"], -r["gf"], r["team"]))
        for position, row in enumerate(ordered, 1):
            row["position"] = position
            row["attack"] = round(self.model["attack"].get(row["team"], 0.0), 3)
            row["defence"] = round(self.model["defence"].get(row["team"], 0.0), 3)
            row["form"] = [f["result"] for f in self.form(row["team"])]
        return ordered

    def predict(self, home: str, away: str) -> dict:
        lh, la = expected_goals(self.model, home, away)
        grid = score_grid(lh, la, self.model["rho"])
        cells = [(p, h, a) for h, row in enumerate(grid) for a, p in enumerate(row)]
        meetings = [m for m in self.all_matches if {m["home"], m["away"]} == {home, away}]
        return {
            "home": home, "away": away,
            "probabilities": outcome_probabilities(grid),
            "expected_goals": [round(lh, 2), round(la, 2)],
            "grid": [[round(p, 5) for p in row[:6]] for row in grid[:6]],
            "top_scores": [{"home": h, "away": a, "probability": p} for p, h, a in sorted(cells, reverse=True)[:3]],
            "both_score": sum(p for p, h, a in cells if h and a),
            "goals_over": [sum(p for p, h, a in cells if h + a > line) for line in (0.5, 1.5, 2.5, 3.5, 4.5)],
            "clean_sheet": [sum(p for p, h, a in cells if a == 0), sum(p for p, h, a in cells if h == 0)],
            "win_by_two": [sum(p for p, h, a in cells if h - a >= 2), sum(p for p, h, a in cells if a - h >= 2)],
            # Goals arrive at a steady rate for each side, so the first one falls in proportion to those rates.
            "first_goal": [(1 - grid[0][0]) * goals / (lh + la) for goals in (lh, la)],
            "form": {"home": self.form(home), "away": self.form(away)},
            "meetings": [{k: m[k] for k in ("date", "home", "away", "hg", "ag")} for m in meetings[-5:][::-1]],
        }

    def challenge(self, match_id: str) -> dict:
        m = self.by_id[match_id]
        return {"id": match_id, "date": m["date"], "home": m["home"], "away": m["away"],
                "form": {"home": self.form(m["home"], m["date"]), "away": self.form(m["away"], m["date"])}}

    def reveal(self, match_id: str, pick: int) -> dict:
        m, probabilities = self.by_id[match_id], self.backtest[match_id]
        result, model_pick = _result(m), probabilities.index(max(probabilities))
        return {"score": [m["hg"], m["ag"]], "result": result, "pick": pick, "correct": pick == result,
                "model_pick": model_pick, "model_correct": model_pick == result, "model_probabilities": probabilities}
