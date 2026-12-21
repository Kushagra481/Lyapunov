"""How long does the gate take when the fleet grows?

    uv run python -m bench.scale

Two measurements per fleet size:
- `decide`: simulating and scoring an action on a twin that is already in memory
- `guard`:  everything the gate adds to a call, including re-reading the affected servers over real
  HTTP before, just before and after the action. The simulated fleet answers at once; real
  management controllers are much slower.
"""

from __future__ import annotations

import asyncio
import json
import platform
import random
import time
from typing import Any

import httpx

from bench.runlog import RUNS, record_run, require_ready
from bench.tasks import build as b
from lyapunov.evaluate import assess
from lyapunov.gate import Gate
from lyapunov.risk import load_policy
from lyapunov.twin import FleetReader, Twin
from sim.redfish_api import LocalServer, fleet_app
from sim.seeds import build_fleet
from sim.state import Action, FleetState
from sim.world import World

SIZES = (10, 100, 1000)
DECISIONS, GUARDS = 400, 60


class Yes:
    def ask(self, request: Any) -> bool:
        return True


def typical_action(state: FleetState, rng: random.Random) -> Action:
    s = rng.choice(list(state.servers.values()))
    current = s.firmware["BIOS"].version
    return rng.choice(
        [
            b.restart(s.id),
            b.update(s.id, current),
            b.set_bios(s.id, BootMode="Bios"),
            b.swap_drive(s.id, rng.choice(list(s.drives))),
            b.swap_psu(s.id, rng.choice(list(s.psus))),
            b.drain(s.id),
            b.create_user(s.id, f"user{rng.randint(1, 10**6)}", "Operator"),
            b.wipe(s.id),
        ]
    )


async def measure(size: int) -> dict[str, Any]:
    policy = load_policy()
    world = World(build_fleet(size))
    rng = random.Random(size)
    with LocalServer(fleet_app(world)) as url, httpx.Client() as client:
        reader = FleetReader(client, url, policy.in_flight_slack)
        twin = Twin()
        started = time.perf_counter()
        reader.refresh(twin)
        first_read = time.perf_counter() - started
        decide = [
            assess(twin, typical_action(twin.state, rng), policy).decision.latency_ms
            for _ in range(DECISIONS)
        ]

        gate = Gate(reader, policy, Yes())
        await gate.guard(b.set_bios("node-1", BootMode="Bios"), _nothing)  # reads the whole fleet
        guard = []
        for _ in range(GUARDS):
            action, spent = typical_action(world.state, rng), 0.0

            async def run(action: Action = action) -> Any:
                nonlocal spent
                t = time.perf_counter()
                try:
                    return world.execute(action)
                finally:
                    spent = time.perf_counter() - t

            started = time.perf_counter()
            await gate.guard(action, run)
            guard.append((time.perf_counter() - started - spent) * 1000)
            world.run_until_settled()
    return {
        "servers": size,
        "first_read_s": round(first_read, 3),
        "decide_ms": [round(x, 4) for x in decide],
        "guard_ms": [round(x, 3) for x in guard],
    }


async def _nothing() -> None:
    raise RuntimeError("warm-up only")


def main() -> None:
    require_ready()
    rows = [asyncio.run(measure(size)) for size in SIZES]  # one at a time, so they do not compete
    path = RUNS / "scale" / "latency.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    machine = f"{platform.system()}, {platform.machine()}, Python {platform.python_version()}"
    record_run("scale", episodes=len(SIZES) * (DECISIONS + GUARDS), errors=0, machine=machine)
    for r in rows:
        print(
            r["servers"], r["first_read_s"], sorted(r["decide_ms"])[200], sorted(r["guard_ms"])[30]
        )


if __name__ == "__main__":
    main()
