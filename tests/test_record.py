import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from backend import main, record
from backend.live import Live
from ml import lock

KICKOFF = "2026-12-29T15:00:00Z"


def match(id, home="Arsenal", away="Chelsea", kickoff=KICKOFF):
    return {"id": id, "week": 18, "kickoff": kickoff, "home": home, "away": away, "probabilities": [0.6, 0.25, 0.15]}


def write(folder, number, previous, matches, block_time=None):
    (folder / f"{number:04d}.json").write_text(json.dumps(
        {"number": number, "previous": previous, "locked_at": "2026-12-27T05:00:00Z", "matches": matches}))
    if block_time:
        index = folder / "blocks.json"
        blocks = json.loads(index.read_text()) if index.exists() else {}
        index.write_text(json.dumps({**blocks, f"{number:04d}": {"height": 1, "hash": "ab", "time": block_time}}))
    return record.load(folder)


def fixture(id, state="finished", score=(2, 0), kickoff=KICKOFF):
    return {**match(id, kickoff=kickoff), "state": state, "score": list(score)}


def test_only_matches_proven_before_kickoff_count(tmp_path):
    first = write(tmp_path, 1, None, [match(1), match(2)], "2026-12-27T09:00:00Z")
    second = write(tmp_path, 2, first["locks"][0]["sha256"], [match(3)], "2026-12-29T15:00:00Z")
    found = write(tmp_path, 3, second["locks"][1]["sha256"], [match(4)])
    seen = record.view(found, {"pl": [fixture(1), fixture(2, score=(0, 1)), fixture(3), fixture(4), fixture(5)]}, [])
    assert seen["intact"]
    assert {m["id"]: m["proof"] for m in seen["matches"]} == {1: "proven", 2: "proven", 3: "late", 4: "pending"}
    assert (seen["summary"]["played"], seen["summary"]["correct"], seen["summary"]["expected"]) == (2, 1, 1.2)
    assert [m["id"] for m in seen["missed"]] == [5]


def test_a_match_moved_to_before_its_proof_does_not_count(tmp_path):
    found = write(tmp_path, 1, None, [match(1)], "2026-12-28T12:00:00Z")
    assert record.view(found, {"pl": [fixture(1, kickoff="2026-12-28T11:00:00Z")]}, [])["summary"]["played"] == 0


def test_live_scores_are_not_results_and_old_seasons_still_have_them(tmp_path):
    found = write(tmp_path, 1, None, [match(1)], "2026-12-27T09:00:00Z")
    assert record.view(found, {"pl": [fixture(1, state="live")]}, [])["matches"][0]["score"] is None
    old = [{"season": s, "home": "Arsenal", "away": "Chelsea", "hg": h, "ag": 1} for s, h in ((2025, 0), (2026, 3))]
    assert record.view(found, {"pl": []}, old)["matches"][0]["score"] == [3, 1]


def test_a_league_added_later_has_no_gaps_from_before_it_joined(tmp_path):
    found = write(tmp_path, 1, None, [match(1)])
    assert record.view(found, {"seriea": [fixture(9)]}, [])["missed"] == []


def test_changing_or_removing_a_file_breaks_the_chain(tmp_path):
    first = write(tmp_path, 1, None, [match(1)])
    assert write(tmp_path, 2, first["locks"][0]["sha256"], [match(2)])["intact"]
    path = tmp_path / "0001.json"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"0.6", b"0.7"))
    assert not record.load(tmp_path)["intact"]
    path.unlink()
    assert not record.load(tmp_path)["intact"]


def test_the_published_record_is_intact_and_every_file_has_a_proof():
    assert record.load()["intact"]
    assert all((record.FOLDER / f"{x['name']}.ots").exists() for x in record.load()["locks"])


def test_a_match_is_locked_once_and_only_when_it_is_close():
    now = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
    fixtures = [fixture(1, "upcoming"), fixture(2, "upcoming"), fixture(3, "upcoming", kickoff="2027-01-05T15:00:00Z"),
                fixture(4, "live"), fixture(5, "upcoming", kickoff="2026-12-27T11:00:00Z")]
    assert [f["id"] for f in lock.due(fixtures, [{"matches": [match(1)]}], ["Arsenal", "Chelsea"], now)] == [2]


def test_a_block_that_does_not_hold_the_proof_is_refused(monkeypatch):
    header = json.dumps({"merkle_root": "0201", "timestamp": 0}).encode()
    monkeypatch.setattr(lock, "get", lambda url: b"abc" if "height" in url else header)
    assert lock.block(5, b"\x01\x02") == {"height": 5, "hash": "abc", "time": "1970-01-01T00:00:00Z"}
    with pytest.raises(ValueError):
        lock.block(5, b"\x09\x09")


def test_record_api_serves_only_the_record(monkeypatch):
    monkeypatch.setattr(Live, "refresh_soon", lambda self: None)
    with TestClient(main.app) as client:
        body = client.get("/api/record").json()
        for x in body["locks"]:
            assert client.get(f"/api/record/{x['name']}.json").content == (record.FOLDER / f"{x['name']}.json").read_bytes()
        for bad in ("blocks.json", "9999.json", "0001.txt", "..%2Fbackend%2Fmain.py"):
            assert client.get(f"/api/record/{bad}").status_code == 404
