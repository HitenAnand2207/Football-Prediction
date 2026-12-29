"""Lock the next predictions in public, before kick-off.

    python -m ml.lock

Saves every match in the next three days that isn't locked yet, then has the file timestamped in Bitcoin
through OpenTimestamps. Only a salted hash leaves the computer. No wallet, key or token is involved.
It also collects the Bitcoin block for earlier locks, which takes a few hours to exist.
.github/workflows/lock.yml runs this every day.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from opentimestamps.calendar import DEFAULT_AGGREGATORS, DEFAULT_CALENDAR_WHITELIST, RemoteCalendar
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
from opentimestamps.core.op import OpAppend, OpSHA256
from opentimestamps.core.serialize import StreamDeserializationContext, StreamSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile

from backend.http import get
from backend.laliga import LaLiga
from backend.live import Live
from backend.record import FOLDER, load

AHEAD = timedelta(days=3)  # a proof needs hours to reach Bitcoin, and a failed run needs another chance
EXPLORER = "https://blockstream.info/api"


def due(fixtures: list[dict], locks: list[dict], teams: list[str], now: datetime) -> list[dict]:
    """Matches that start soon and aren't locked. A locked match is never predicted again."""
    locked = {m["id"] for lock in locks for m in lock["matches"]}
    return [f for f in fixtures if f["state"] == "upcoming" and f["id"] not in locked and {f["home"], f["away"]} <= set(teams)
            and now < datetime.fromisoformat(f["kickoff"]) <= now + AHEAD]


def stamp(path: Path) -> None:
    """Write the proof next to `path`. Two calendars must accept it, in case one disappears."""
    with path.open("rb") as file:
        proof = DetachedTimestampFile.from_fd(OpSHA256(), file)
    salted = proof.timestamp.ops.add(OpAppend(os.urandom(16))).ops.add(OpSHA256())
    accepted = 0
    for url in DEFAULT_AGGREGATORS:
        try:
            salted.merge(RemoteCalendar(url).submit(salted.msg, timeout=15))
            accepted += 1
        except Exception as error:
            print(f"{url} did not answer: {error}")
    if accepted < 2:
        raise OSError("Fewer than two timestamp calendars answered.")
    save(proof, path.with_suffix(".ots"))


def save(proof: DetachedTimestampFile, path: Path) -> None:
    with path.open("wb") as file:
        proof.serialize(StreamSerializationContext(file))


def nodes(timestamp):
    yield timestamp
    for child in timestamp.ops.values():
        yield from nodes(child)


def upgrade(path: Path) -> dict | None:
    """Ask the calendars for the finished proof. Returns its Bitcoin block once there is one."""
    with path.open("rb") as file:
        proof = DetachedTimestampFile.deserialize(StreamDeserializationContext(file))
    for node in list(nodes(proof.timestamp)):
        for attestation in list(node.attestations):
            if isinstance(attestation, PendingAttestation) and attestation.uri in DEFAULT_CALENDAR_WHITELIST:
                try:
                    node.merge(RemoteCalendar(attestation.uri).get_timestamp(node.msg, timeout=15))
                except Exception as error:  # normal until the block exists
                    print(f"{path.name}, {attestation.uri}: {error}")
    save(proof, path)
    found = sorted((a.height, node.msg) for node in nodes(proof.timestamp) for a in node.attestations
                   if isinstance(a, BitcoinBlockHeaderAttestation))
    return block(*found[0]) if found else None


def block(height: int, merkle_root: bytes) -> dict:
    """Look the block up, and refuse it unless it really contains the proof."""
    block_hash = get(f"{EXPLORER}/block-height/{height}").decode()
    header = json.loads(get(f"{EXPLORER}/block/{block_hash}"))
    if header["merkle_root"] != merkle_root[::-1].hex():
        raise ValueError(f"Bitcoin block {height} does not match the proof.")
    return {"height": height, "hash": block_hash,
            "time": datetime.fromtimestamp(header["timestamp"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def main() -> None:
    record = load()
    if not record["intact"]:
        raise SystemExit("A locked file was changed or removed. Restore it from git before locking more.")
    locks = record["locks"]

    now = datetime.now(timezone.utc)
    matches, through, failed = [], {}, []
    for code, live in (("pl", Live()), ("laliga", LaLiga())):
        try:
            live.load_results()
            live.load_players()
        except Exception as error:  # skip this league: a stale prediction can't be taken back
            failed.append(f"{live.name}: {error}")
            continue
        through[code] = live.league.matches[-1]["date"]
        for f in due(live.fixtures, locks, live.league.teams, now):
            p = live.league.predict(f["home"], f["away"])
            top = p["top_scores"][0]
            matches.append({"league": code, **{k: f[k] for k in ("id", "week", "kickoff", "home", "away")},
                            "probabilities": [round(x, 4) for x in p["probabilities"]],
                            "expected_goals": p["expected_goals"], "top_score": [top["home"], top["away"]]})
    if matches:
        path = FOLDER / f"{len(locks) + 1:04d}.json"
        path.write_bytes(json.dumps({
            "number": len(locks) + 1, "previous": locks[-1]["sha256"] if locks else None,
            "locked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "results_through": through,
            "code": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "matches": matches,
        }, indent=1).encode())
        try:
            stamp(path)
        except Exception:
            path.unlink()  # never keep a lock without a proof
            raise
        print(f"Locked {len(matches)} matches in {path.name}")

    blocks = {lock["name"]: lock["block"] for lock in locks if lock["block"]}
    for lock in locks:
        if not lock["block"] and (found := upgrade(FOLDER / f"{lock['name']}.ots")):
            blocks[lock["name"]] = found
            print(f"{lock['name']} is in Bitcoin block {found['height']}")
    if blocks:
        (FOLDER / "blocks.json").write_bytes(json.dumps(blocks, indent=1).encode())
    if failed:  # shown as a failed run, after everything else is saved
        raise SystemExit("Nothing was locked for " + "; ".join(failed))


if __name__ == "__main__":
    main()
