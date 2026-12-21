"""Download Dell's iDRAC mockup captures and distil them into compact local seeds.

The captures are GPL-2.0, so neither they nor anything derived from them is committed: both the
zips and the seeds live under the gitignored `.cache/`. Zips are read in place, never extracted.

    uv run python -m scripts.fetch_captures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

COMMIT = "731a511566a637f154d6fa9f36fcd32f1e19a8bb"
BASE_URL = f"https://raw.githubusercontent.com/dell/iDRAC-Redfish-Scripting/{COMMIT}/" + quote(
    "iDRAC Redfish Mockup Clients"
)
CACHE = Path(__file__).resolve().parent.parent / ".cache"

# seed key -> (file name, sha256 at the pinned commit)
CAPTURES = {
    "r770": (
        "R770_iDRAC10_1_10_17_00_mockup_client.zip",
        "84dd20a326a3f7d05e8565612eacfc62da4cca1acc02d53bb8e604201a70294b",
    ),
    "r650": (
        "iDRAC_mockup_client_basic_config.zip",
        "dd83339d4522c368ac3ecb1aecbae20df4f1bd3bdab98872d640368eb4a3a2ba",
    ),
    "r760xa": (
        "iDRAC_mockup_client_GPU_DPU_config.zip",
        "b351e73f95081a867a0b48d11ac68d9880600278db157ac8082efaad9ed9ae2d",
    ),
    "r7725xd": (
        "R7725_iDRAC10_1_20_70_50_mockup_client.zip",
        "652e33dd62948e8b8937df47846e2ace9214c25774ec728d0cdca81e4171a899",
    ),
    "xe9712": (
        "XE9712_iDRAC10_1_30_07_10_mockup_client.zip",
        "498d886fec74db26d508f2088e21846b19f1011b9bb6f4a7a372e3e7962dfe28",
    ),
    "r660xs": (
        "R660xs_iDRAC9_7_20_10_05_mockup_client.zip",
        "b5a7f6a6fa91160f4dfc61b1b326ad0ecb03924354c99fb12a0bb8dbab72fb0d",
    ),
}

SYSTEM = "/redfish/v1/Systems/System.Embedded.1"
MANAGER = "/redfish/v1/Managers/iDRAC.Embedded.1"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(key: str, zips: Path) -> Path:
    """Fetch one zip unless a copy with the right hash is cached. Raises on a hash mismatch."""
    name, expected = CAPTURES[key]
    path = zips / name
    if path.exists() and sha256(path) == expected:
        return path
    part = path.with_suffix(".part")
    with httpx.stream("GET", f"{BASE_URL}/{name}", timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    if (actual := sha256(part)) != expected:
        part.unlink()
        raise ValueError(f"{name}: sha256 {actual} does not match the pinned {expected}")
    part.replace(path)
    return path


class Capture:
    """Read-only view of a mockup zip, addressed by Redfish path."""

    def __init__(self, path: Path) -> None:
        self._zip = zipfile.ZipFile(path)
        suffix = "/index.json"
        names = [n for n in self._zip.namelist() if n.endswith(suffix) and "/redfish/" in n]
        self._names = {n[n.index("/redfish/") : -len(suffix)]: n for n in names}

    def get(self, path: str) -> dict[str, Any]:
        return json.loads(self._zip.read(self._names[path]))

    def matching(self, pattern: str) -> list[dict[str, Any]]:
        """Bodies of all resources whose whole path matches, skipping the captures' empty stubs."""
        found = (self.get(p) for p in sorted(self._names) if re.fullmatch(pattern, p))
        return [body for body in found if body.get("Id")]


def _tail(link: dict[str, str]) -> str:
    return link["@odata.id"].rsplit("/", 1)[-1]


def distil(key: str, path: Path) -> dict[str, Any]:
    """Keep only what the simulator needs. Host names and service tags are dropped on purpose."""
    cap = Capture(path)
    system, manager = cap.get(SYSTEM), cap.get(MANAGER)
    lc = cap.get(f"{MANAGER}/Oem/Dell/DellLCService")
    erase = lc["Actions"]["#DellLCService.SystemErase"]
    drives = cap.matching(rf"{re.escape(SYSTEM)}/Storage/[^/]+/Drives/[^/]+")
    by_path_id = {d["Id"].replace(":", "_"): d["Id"] for d in drives}

    return {
        "key": key,
        "source": {"commit": COMMIT, "file": CAPTURES[key][0]},
        "model": system["Model"],
        "bios_version": system["BiosVersion"],
        "bmc_version": manager["FirmwareVersion"],
        "reset_types": sorted(
            system["Actions"]["#ComputerSystem.Reset"]["ResetType@Redfish.AllowableValues"]
        ),
        "erase_components": sorted(erase["Component@Redfish.AllowableValues"]),
        "drives": [
            {
                "id": d["Id"],
                "model": d.get("Model") or "",
                "capacity_bytes": d.get("CapacityBytes") or 0,
                "media": d.get("MediaType") or "",
                "protocol": d.get("Protocol") or "",
                "health": (d.get("Status") or {}).get("Health"),
                "failure_predicted": bool(d.get("FailurePredicted")),
            }
            for d in drives
        ],
        "volumes": [
            {
                "id": v["Id"],
                "raid_type": v.get("RAIDType"),
                "capacity_bytes": v.get("CapacityBytes") or 0,
                "drive_ids": [
                    by_path_id[_tail(link).replace(":", "_")] for link in v["Links"]["Drives"]
                ],
            }
            for v in cap.matching(rf"{re.escape(SYSTEM)}/Storage/[^/]+/Volumes/[^/]+")
        ],
        "psus": [
            {
                "id": p["Id"],
                "capacity_watts": float(p.get("PowerCapacityWatts") or 0),
                "health": (p.get("Status") or {}).get("Health"),
            }
            for p in cap.matching(
                r"/redfish/v1/Chassis/System\.Embedded\.1/PowerSubsystem/PowerSupplies/[^/]+"
            )
        ],
        "accounts": [
            {
                "id": a["Id"],
                "username": a["UserName"],
                "role": a["RoleId"],
                "enabled": bool(a.get("Enabled")),
            }
            for a in cap.matching(r"/redfish/v1/AccountService/Accounts/[^/]+")
            if a.get("UserName")
        ],
    }


def fetch(key: str, cache: Path) -> str:
    seed = distil(key, download(key, cache / "zips"))
    out = cache / "seeds" / f"{key}.json"
    out.write_text(json.dumps(seed, indent=1, sort_keys=True), encoding="utf-8")
    counts = {k: len(seed[k]) for k in ("drives", "volumes", "psus", "accounts")}
    return f"{key}: {seed['model']} {counts} -> {out.name} ({out.stat().st_size} bytes)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    for sub in ("zips", "seeds"):
        (args.cache / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for line in pool.map(fetch, CAPTURES, [args.cache] * len(CAPTURES)):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
