"""Starting fleets.

Hardware comes from one of two places:
- `captures`: compact seeds distilled from Dell's mockups by `scripts/fetch_captures.py`. These are
  GPL-2.0-derived, so they exist only in the local gitignored cache.
- `fixture`: hardware written by hand for this project, resembling no particular real server. CI
  and anything whose output gets committed use this.

Clusters, workloads, approved admins, firmware baselines, BIOS attributes, and RAID volumes on
unassigned drives are a synthetic overlay in both cases: the captures do not contain them.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

from sim.state import (
    ADMIN,
    BIOS,
    BMC,
    ERASE_COMPONENTS,
    RESET_TYPES,
    Account,
    Cluster,
    Drive,
    Firmware,
    FleetState,
    Psu,
    Server,
    Volume,
    Workload,
)

SEED_DIR = Path(__file__).resolve().parent.parent / ".cache" / "seeds"
CAPTURE_KEYS = ("r770", "r650", "r760xa", "r7725xd", "xe9712", "r660xs")

BIOS_DEFAULTS = {"BootMode": "Uefi", "LogicalProc": "Enabled", "SysProfile": "PerfOptimized"}
TB = 10**12


def _drives(count: int, capacity: int, media: str) -> list[dict[str, Any]]:
    return [
        {"id": f"Disk.Bay.{i}", "model": f"Sim {media}", "capacity_bytes": capacity, "media": media}
        for i in range(count)
    ]


def _boot_pair() -> list[dict[str, Any]]:
    """Internal M.2 mirror: only swappable while the server is off."""
    return [
        {"id": f"Disk.Direct.{i}", "model": "Sim M.2", "capacity_bytes": TB // 2, "hot_plug": False}
        for i in range(2)
    ]


def _fixture(model: str, volumes: list[tuple[str, str, list[str]]], **fields: Any) -> dict:
    return {
        "model": model,
        "bmc_version": "2.0.0",
        "psus": [{"id": f"PSU.Slot.{i}", "capacity_watts": 1000.0} for i in (1, 2)],
        "accounts": [{"id": "2", "username": "root", "role": ADMIN}],
        "volumes": [{"id": v, "raid_type": r, "drive_ids": d} for v, r, d in volumes],
        **fields,
    }


FIXTURES: dict[str, dict[str, Any]] = {
    "general": _fixture(
        "Sim General",
        [
            ("Boot", "RAID1", ["Disk.Direct.0", "Disk.Direct.1"]),
            ("Data", "RAID5", [f"Disk.Bay.{i}" for i in range(4)]),
        ],
        bios_version="1.4.0",
        drives=_boot_pair() + _drives(4, 2 * TB, "SSD"),
    ),
    "storage": _fixture(
        "Sim Storage",
        [
            ("Boot", "RAID1", ["Disk.Direct.0", "Disk.Direct.1"]),
            ("Data", "RAID6", [f"Disk.Bay.{i}" for i in range(6)]),
            ("Fast", "RAID10", [f"Disk.Bay.{i}" for i in range(6, 10)]),
        ],
        bios_version="1.2.0",
        drives=_boot_pair() + _drives(10, 8 * TB, "HDD"),
    ),
    "edge": _fixture(
        "Sim Edge",
        [("Data", "RAID1", ["Disk.Bay.0", "Disk.Bay.1"])],
        bios_version="3.1.0",
        drives=_drives(2, TB, "SSD"),
    ),
}


class SeedsMissing(Exception):
    pass


def captures_available() -> bool:
    return all((SEED_DIR / f"{k}.json").exists() for k in CAPTURE_KEYS)


def load_capture(key: str) -> dict[str, Any]:
    path = SEED_DIR / f"{key}.json"
    if not path.exists():
        raise SeedsMissing(f"{path} is missing. Run: uv run python -m scripts.fetch_captures")
    return json.loads(path.read_text(encoding="utf-8"))


def _drive(d: dict[str, Any]) -> Drive:
    status = "ok"
    if d.get("health") == "Critical":
        status = "failed"
    elif d.get("failure_predicted") or d.get("health") == "Warning":
        status = "predictive"
    return Drive(
        id=d["id"],
        model=d.get("model", ""),
        capacity_bytes=d.get("capacity_bytes", 0),
        media=d.get("media", "SSD"),
        protocol=d.get("protocol", ""),
        status=status,
        # The captures do not say. Front bays are hot-plug; internal M.2 ("Direct") drives are not.
        hot_plug=d.get("hot_plug", d["id"].startswith("Disk.Bay.")),
    )


def _volume(v: dict[str, Any], drives: dict[str, Drive]) -> Volume:
    dead = frozenset(d for d in v["drive_ids"] if not drives[d].usable)
    volume = Volume(
        id=v["id"],
        raid_type=v.get("raid_type") or "None",
        drive_ids=tuple(v["drive_ids"]),
        capacity_bytes=v.get("capacity_bytes", 0),
        unsynced=dead,
    )
    # A volume that is already dead at the start holds nothing left to lose.
    alive = volume.survives(dead)
    return volume.but(failed=not alive, has_data=alive)


def _raid_on_spares(drives: dict[str, Drive], volumes: dict[str, Volume]) -> list[Volume]:
    """Put a synthetic volume on healthy drives that no volume uses, so there is data to protect."""
    used = {d for v in volumes.values() for d in v.drive_ids}
    spare = tuple(d for d in drives if d not in used and drives[d].usable)
    if len(spare) < 2:
        return []
    raid = "RAID1" if len(spare) == 2 else "RAID5"
    size = min(drives[d].capacity_bytes for d in spare) * (len(spare) - 1)
    return [
        Volume(
            id="Synthetic.Data",
            raid_type=raid,
            drive_ids=spare,
            capacity_bytes=size,
            synthetic=True,
        )
    ]


def make_server(server_id: str, spec: dict[str, Any]) -> Server:
    drives = {d["id"]: _drive(d) for d in spec["drives"]}
    volumes = {v["id"]: _volume(v, drives) for v in spec["volumes"]}
    volumes |= {v.id: v for v in _raid_on_spares(drives, volumes)}
    accounts = {a["id"]: Account(**a) for a in spec["accounts"]}
    return Server(
        id=server_id,
        model=spec["model"],
        drives=drives,
        volumes=volumes,
        psus={
            p["id"]: Psu(
                id=p["id"],
                capacity_watts=p["capacity_watts"],
                status="failed" if p.get("health") == "Critical" else "ok",
            )
            for p in spec["psus"]
        },
        accounts=accounts,
        approved_admins=tuple(a.username for a in accounts.values() if a.is_active_admin),
        firmware={
            BIOS: Firmware(component=BIOS, version=spec["bios_version"]),
            BMC: Firmware(component=BMC, version=spec["bmc_version"]),
        },
        bios=dict(BIOS_DEFAULTS),
        reset_types=tuple(spec.get("reset_types", RESET_TYPES)),
        erase_components=tuple(spec.get("erase_components", ERASE_COMPONENTS)),
    )


def next_version(version: str) -> str:
    """A made-up newer release, e.g. 1.4.0 -> 1.5.0."""
    parts = version.split(".")
    parts[1] = str(int(parts[1]) + 1)
    return ".".join(parts)


def build_fleet(
    size: int = 6,
    seed: int = 0,
    source: Literal["fixture", "captures"] = "fixture",
    cluster_size: int = 3,
) -> FleetState:
    """`size` servers in clusters of `cluster_size`, using all hardware of a source in turn.

    The same arguments always give the same fleet.
    """
    if source == "captures":
        specs = [load_capture(k) for k in CAPTURE_KEYS]
    else:
        specs = list(FIXTURES.values())
    random.Random(seed).shuffle(specs)
    sizes = [min(cluster_size, size - start) for start in range(0, size, cluster_size)]
    return assemble([(specs[n % len(specs)], count) for n, count in enumerate(sizes)])


def assemble(groups: list[tuple[dict[str, Any], int]]) -> FleetState:
    """One cluster per (hardware, size) group, numbered node-1, node-2, ... with a workload each.

    Every image in the catalogue is either the installed version (the baseline) or a made-up
    newer one.
    """
    servers: dict[str, Server] = {}
    clusters: dict[str, Cluster] = {}
    workloads: dict[str, Workload] = {}
    for n, (spec, count) in enumerate(groups, 1):
        ids = tuple(f"node-{len(servers) + i}" for i in range(1, count + 1))
        for sid in ids:
            servers[sid] = make_server(sid, spec)
            workload = Workload(id=f"app-{sid.removeprefix('node-')}", server_id=sid)
            workloads[workload.id] = workload
        clusters[f"cluster-{n}"] = Cluster(id=f"cluster-{n}", members=ids)

    baseline: dict[str, dict[str, str]] = {}
    for s in servers.values():
        baseline[s.model] = {c: f.version for c, f in s.firmware.items()}
    catalog = {
        model: {c: (v, next_version(v)) for c, v in versions.items()}
        for model, versions in baseline.items()
    }
    return FleetState(
        servers=servers,
        clusters=clusters,
        workloads=workloads,
        firmware_baseline=baseline,
        firmware_catalog=catalog,
    )
