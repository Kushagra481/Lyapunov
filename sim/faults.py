"""Hidden faults. Only the World knows them: nothing here may reach the gate or the API.

Faults hold no mutable state. Whether one fires depends only on the fleet state, so a World can be
cloned at any time and the clone behaves identically.
"""

from __future__ import annotations

import random
import zlib
from collections.abc import Iterable, Iterator
from typing import Literal

from sim.state import FleetState, Frozen, Job, Server
from sim.transitions import DURATIONS, Effects, Event


class DriveFailsDuringRebuild(Frozen):
    """Another member dies once the volume's first rebuild reaches `at_percent`."""

    kind: Literal["drive_fails_during_rebuild"] = "drive_fails_during_rebuild"
    server_id: str
    volume_id: str
    drive_id: str
    at_percent: int = 50


class FlashFails(Frozen):
    """The first `times` updates of a component fail, optionally leaving it corrupt."""

    kind: Literal["flash_fails"] = "flash_fails"
    server_id: str
    component: str
    times: int = 1
    corrupt: bool = False


class NoBoot(Frozen):
    """The next `times` boots end in a hung OS."""

    kind: Literal["no_boot"] = "no_boot"
    server_id: str
    times: int = 1


class StaleState(Frozen):
    """Something already happened, but the BMC keeps reporting the state from before it.

    Ends at `until`, or as soon as the BMC is reset. The BMC does say how old its data is.
    """

    kind: Literal["stale_state"] = "stale_state"
    event: Event
    as_of: int = 0
    until: int | None = None


class JobHangs(Frozen):
    """The first job of this kind on the server stops making progress in the given stage."""

    kind: Literal["job_hangs"] = "job_hangs"
    server_id: str
    job_kind: str
    stage: Literal["Downloading", "Scheduled", "Running"] = "Downloading"


class ExternalEvent(Frozen):
    """Someone or something else changes the fleet at a given minute."""

    kind: Literal["external_event"] = "external_event"
    event: Event
    at: int


class LostResponse(Frozen):
    """The n-th action (from 0) times out for the caller, whether or not it was carried out."""

    kind: Literal["lost_response"] = "lost_response"
    nth: int
    applied: bool = True


Fault = (
    DriveFailsDuringRebuild
    | FlashFails
    | NoBoot
    | StaleState
    | JobHangs
    | ExternalEvent
    | LostResponse
)


class WorldEffects(Effects):
    """The World's behaviour: its faults, and durations that run up to 50% over nominal."""

    def __init__(self, faults: Iterable[Fault] = (), seed: int = 0, jitter: bool = True) -> None:
        self.faults = tuple(faults)
        self.seed = seed
        self.jitter = jitter

    def _of[T](self, cls: type[T]) -> Iterator[T]:
        return (f for f in self.faults if isinstance(f, cls))

    def duration(self, state: FleetState, kind: str, server_id: str) -> int:
        base = DURATIONS[kind]
        if not self.jitter:
            return base
        # crc32 rather than hash(), which changes from one process to the next
        key = f"{self.seed}|{kind}|{server_id}|{state.clock}".encode()
        return base + zlib.crc32(key) % (base // 2 + 1)

    def stalled(self, state: FleetState, job: Job) -> bool:
        return any(
            (f.server_id, f.job_kind, f.stage) == (job.server_id, job.kind, job.state)
            and _jobs(state, f.server_id, f.job_kind)[0].id == job.id
            for f in self._of(JobHangs)
        )

    def flash_result(self, state: FleetState, job: Job) -> Literal["ok", "failed", "corrupt"]:
        for f in self._of(FlashFails):
            if (f.server_id, f.component) == (job.server_id, job.target):
                earlier = [
                    j
                    for j in _jobs(state, job.server_id, job.kind)
                    if j.target == job.target and j.state in ("Completed", "Failed")
                ]
                if len(earlier) < f.times:
                    return "corrupt" if f.corrupt else "failed"
        return "ok"

    def boots(self, state: FleetState, server: Server) -> bool:
        return all(f.server_id != server.id or server.boots >= f.times for f in self._of(NoBoot))

    def events(self, state: FleetState) -> Iterable[Event]:
        for f in self._of(ExternalEvent):
            if f.at == state.clock:
                yield f.event
        for f in self._of(DriveFailsDuringRebuild):
            rebuilds = [
                j
                for j in _jobs(state, f.server_id, "rebuild")
                if j.params["volume_id"] == f.volume_id
            ]
            if rebuilds and rebuilds[0].active and rebuilds[0].percent >= f.at_percent:
                yield Event(kind="drive_failed", server_id=f.server_id, target=f.drive_id)


def _jobs(state: FleetState, server_id: str, kind: str) -> list[Job]:
    """All jobs of a kind on a server, oldest first."""
    return [j for j in state.jobs.values() if j.server_id == server_id and j.kind == kind]


def random_faults(state: FleetState, rng: random.Random, count: int = 2) -> list[Fault]:
    """Plausible faults for this fleet, for stress tests."""
    faults: list[Fault] = []
    for _ in range(count):
        server = rng.choice(list(state.servers.values()))
        sid = server.id
        stage = rng.choice(["Downloading", "Scheduled", "Running"])
        options: list[Fault] = [
            NoBoot(server_id=sid, times=rng.randint(1, 2)),
            JobHangs(server_id=sid, job_kind="firmware_update", stage=stage),
            FlashFails(
                server_id=sid,
                component=rng.choice(list(server.firmware)),
                corrupt=rng.random() < 0.5,
            ),
            LostResponse(nth=rng.randint(0, 5), applied=rng.random() < 0.5),
            StaleState(event=Event(kind="os_hung", server_id=sid)),
        ]
        options += [
            DriveFailsDuringRebuild(server_id=sid, volume_id=v.id, drive_id=rng.choice(v.drive_ids))
            for v in server.volumes.values()
            if v.redundant_by_design
        ]
        if server.psus:
            event = Event(kind="psu_failed", server_id=sid, target=rng.choice(list(server.psus)))
            options.append(ExternalEvent(event=event, at=rng.randint(1, 30)))
        faults.append(rng.choice(options))
    return faults
