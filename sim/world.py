"""The simulated "real" fleet: true state, hidden faults, and the history of both.

The gate must never hold a World. It sees only what `sim.redfish_api` reports.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Iterable

from sim.faults import Fault, LostResponse, StaleState, WorldEffects
from sim.state import Action, FleetState, Server
from sim.transitions import apply, happen, is_settled, tick, wait_minutes


class ResponseLost(Exception):
    """The caller gets no answer. The action may or may not have happened."""


class World:
    def __init__(
        self,
        state: FleetState,
        faults: Iterable[Fault] = (),
        seed: int = 0,
        jitter: bool = True,
    ) -> None:
        self.fx = WorldEffects(faults, seed, jitter)
        self.lock = threading.RLock()
        self.actions: list[Action] = []
        # Servers whose BMC still reports an old picture.
        self._stale: dict[str, tuple[Server, StaleState]] = {}
        for f in self.fx.faults:
            if isinstance(f, StaleState):
                sid = f.event.server_id
                self._stale.setdefault(sid, (state.servers[sid], f))
                state = happen(state, f.event, self.fx)
        self.trace: list[FleetState] = [state]

    @property
    def state(self) -> FleetState:
        return self.trace[-1]

    def clone(self) -> World:
        """An independent copy with the same future, for finding out what an action would do."""
        with self.lock:
            other = copy.copy(self)
            other.lock = threading.RLock()
            other.actions = list(self.actions)
            other.trace = list(self.trace)
            other._stale = dict(self._stale)
            return other

    def execute(self, action: Action) -> FleetState:
        """Start an action (or wait). Raises ActionError if refused, ResponseLost on a timeout."""
        with self.lock:
            nth = len(self.actions)
            lost = [f for f in self.fx.faults if isinstance(f, LostResponse) and f.nth == nth]
            if lost and not lost[0].applied:
                self.actions.append(action)
                raise ResponseLost
            self._push(apply(self.state, action, self.fx))
            self.actions.append(action)
            self.advance(wait_minutes(action))
            if lost:
                raise ResponseLost
            return self.state

    def advance(self, minutes: int) -> None:
        with self.lock:
            for _ in range(minutes):
                self._push(tick(self.state, self.fx))

    def run_until_settled(self, limit: int = 500) -> bool:
        """Let started work finish. False if something is still stuck at the limit."""
        with self.lock:
            for _ in range(limit):
                if is_settled(self.state):
                    break
                self.advance(1)
            return is_settled(self.state)

    def reported(self) -> FleetState:
        """What the management APIs show, which may lag behind the truth."""
        with self.lock:
            old = {sid: server for sid, (server, _) in self._stale.items()}
            return self.state.but(servers={**self.state.servers, **old}) if old else self.state

    def data_minute(self, server_id: str) -> int:
        """When the data this server's BMC reports was collected."""
        with self.lock:
            stale = self._stale.get(server_id)
            return stale[1].as_of if stale else self.state.clock

    def _push(self, state: FleetState) -> None:
        if state is not self.state:
            self.trace.append(state)
        self._stale = {
            sid: (server, f)
            for sid, (server, f) in self._stale.items()
            if (f.until is None or state.clock < f.until) and state.servers[sid].bmc == "ok"
        }
