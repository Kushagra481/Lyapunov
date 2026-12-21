import hashlib
import subprocess

import pytest

from scripts import fetch_captures
from sim.seeds import (
    CAPTURE_KEYS,
    SEED_DIR,
    SeedsMissing,
    build_fleet,
    captures_available,
    load_capture,
    make_server,
)
from sim.state import problems

needs_captures = pytest.mark.skipif(
    not captures_available(), reason="run scripts/fetch_captures.py first"
)


def test_fixture_fleet_is_sound_and_repeatable():
    fleet = build_fleet(18)
    assert problems(fleet) == []
    assert fleet == build_fleet(18)
    assert all(c.quorum == 2 for c in fleet.clusters.values())
    assert all(s.active_admins and s.power_redundant for s in fleet.servers.values())


def test_a_thousand_servers():
    fleet = build_fleet(1000)
    assert len(fleet.servers) == 1000 and problems(fleet) == []


def test_missing_captures_say_what_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr("sim.seeds.SEED_DIR", tmp_path)
    with pytest.raises(SeedsMissing, match="fetch_captures"):
        load_capture("r770")


def test_a_download_with_the_wrong_hash_is_discarded(monkeypatch, tmp_path):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield b"not the capture"

    monkeypatch.setattr(fetch_captures.httpx, "stream", lambda *a, **k: Response())
    with pytest.raises(ValueError, match=hashlib.sha256(b"not the capture").hexdigest()):
        fetch_captures.download("r770", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_git_ignores_everything_derived_from_the_captures():
    path = SEED_DIR / "r770.json"
    assert (
        subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=SEED_DIR.parents[1]).returncode
        == 0
    )


@needs_captures
@pytest.mark.captures
def test_captures_match_what_we_know_about_them():
    servers = {k: make_server(k, load_capture(k)) for k in CAPTURE_KEYS}
    assert {
        k
        for k, s in servers.items()
        if any(v.raid_type == "RAID1" and not v.synthetic for v in s.volumes.values())
    } == {"r770"}
    assert not servers["xe9712"].psus
    assert sum(d.status == "failed" for d in servers["xe9712"].drives.values()) == 2
    assert servers["r7725xd"].model == "PowerEdge R7725xd"
    assert not servers["r650"].power_redundant  # the capture lists a single supply
    fleet = build_fleet(18, source="captures")
    assert problems(fleet) == []
    assert len({s.model for s in fleet.servers.values()}) == 6
