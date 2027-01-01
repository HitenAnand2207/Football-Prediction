"""The public record: predictions locked before kick-off, and how they turned out.

predictions/0001.json   what was predicted. Never edited. Holds the SHA-256 of the file before it.
predictions/0001.ots    OpenTimestamps proof that the file existed
predictions/blocks.json the Bitcoin block each proof ended up in

ml/lock.py writes them. This module only reads them.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "predictions"


def load(folder: Path = FOLDER) -> dict:
    """Every lock, oldest first, and whether the chain of fingerprints is unbroken."""
    index = folder / "blocks.json"
    blocks = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    locks, previous, intact = [], None, True
    for number, path in enumerate(sorted(folder.glob("[0-9]*.json")), 1):
        body = path.read_bytes()
        lock = json.loads(body)
        intact = intact and lock["previous"] == previous and lock["number"] == number
        previous = hashlib.sha256(body).hexdigest()
        locks.append({**lock, "name": path.stem, "sha256": previous, "block": blocks.get(path.stem)})
    return {"locks": locks, "intact": intact}


def _when(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def view(record: dict, fixtures: dict[str, list[dict]], results: list[dict]) -> dict:
    """Score the locked predictions. Only a match whose Bitcoin block came before kick-off counts.

    `fixtures` holds each league's matches. A league's gaps count from the first lock that included it.
    """
    since: dict[str, datetime] = {}
    for lock in record["locks"]:
        for code in lock.get("results_through", {"pl": ""}):
            since.setdefault(code, _when(lock["locked_at"]))
    current = {f["id"]: f for listed in fixtures.values() for f in listed}
    # Player data only covers this season. Each pair meets once a season at each ground.
    past = {(m["season"], m["home"], m["away"]): [m["hg"], m["ag"]] for m in results}
    matches, locked = [], set()
    for lock in record["locks"]:
        for m in lock["matches"]:
            locked.add(m["id"])
            fixture = current.get(m["id"], {})
            kickoff = fixture.get("kickoff", m["kickoff"])  # it may have been moved since
            start = _when(kickoff)
            season = start.year if start.month >= 8 else start.year - 1
            score = fixture["score"] if fixture.get("state") == "finished" else past.get((season, m["home"], m["away"]))
            block = lock["block"]
            proof = "pending" if not block else "proven" if _when(block["time"]) < start else "late"
            result = None if not score else 0 if score[0] > score[1] else 1 if score[0] == score[1] else 2
            p = m["probabilities"]
            matches.append({**m, "kickoff": kickoff, "lock": lock["name"], "proof": proof, "score": score, "result": result,
                            "correct": None if result is None else p.index(max(p)) == result})
    counted = [m for m in matches if m["proof"] == "proven" and m["result"] is not None]
    return {
        "intact": record["intact"],
        "summary": {
            "played": len(counted), "correct": sum(m["correct"] for m in counted),
            "expected": round(sum(max(m["probabilities"]) for m in counted), 1),
            "log_loss": sum(-math.log(max(m["probabilities"][m["result"]], 1e-4)) for m in counted) / len(counted) if counted else None,
        },
        "missed": [{k: f[k] for k in ("id", "kickoff", "home", "away")} for code, listed in fixtures.items() if code in since
                   for f in listed if f["state"] != "upcoming" and _when(f["kickoff"]) > since[code] and f["id"] not in locked],
        "matches": sorted(matches, key=lambda m: (m["kickoff"], m["id"]), reverse=True),
        "locks": [{k: lock[k] for k in ("name", "locked_at", "sha256", "block")} for lock in record["locks"][::-1]],
    }
