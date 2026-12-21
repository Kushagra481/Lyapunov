"""The policy, and the risk function V.

V is inspired by Lyapunov functions: a number that is low when the fleet is healthy and that safe
operation should not push up for good. It is not a formal stability proof.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sim.state import FleetState, Server, Volume

POLICY_FILE = Path(__file__).with_name("policy.yaml")

Kind = Literal["reversible", "compensatable", "irreversible"]
HARD_RULES = (
    "quorum_lost",
    "data_lost",
    "admin_lockout",
    "flash_interrupted",
    "workload_killed",
)
TERMS = (
    "member_missing",
    "redundancy",
    "power",
    "workload_down",
    "firmware_policy",
    "firmware_mismatch",
    "firmware_corrupt",
    "admin_lost",
    "unexpected_admin",
)


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    weights: dict[str, float]
    ceiling: float = Field(gt=0)
    hard_rules: tuple[str, ...]
    max_data_age_minutes: int = Field(ge=0)
    in_flight_slack: float = Field(ge=1)
    overdue_factor: float = Field(ge=1)
    overdue_minutes: int = Field(ge=0)
    max_maintenance_minutes: int = Field(gt=0)
    approval_timeout_seconds: float = Field(gt=0)
    actions: dict[Kind, tuple[str, ...]]

    @model_validator(mode="after")
    def _complete(self) -> Policy:
        if set(self.weights) != set(TERMS) or min(self.weights.values()) < 0:
            raise ValueError(f"weights must be non-negative and cover exactly {TERMS}")
        if unknown := set(self.hard_rules) - set(HARD_RULES):
            raise ValueError(f"unknown hard rules {sorted(unknown)}")
        names = [name for group in self.actions.values() for name in group]
        if len(names) != len(set(names)):
            raise ValueError("an action is classified twice")
        return self

    @cached_property
    def _kinds(self) -> dict[str, Kind]:
        return {name: kind for kind, names in self.actions.items() for name in names}

    def kind(self, tool: str) -> Kind | None:
        """None for an action the policy does not know, which must never be allowed."""
        return self._kinds.get(tool)


def load_policy(path: Path = POLICY_FILE) -> Policy:
    return Policy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class RiskScore(BaseModel):
    total: float
    terms: dict[str, float]  # weighted, so they add up to the total


def risk(state: FleetState, policy: Policy, written_off: frozenset[str] = frozenset()) -> RiskScore:
    """V of a state. Storage on `written_off` servers is ignored: it is being erased on purpose."""
    raw = dict.fromkeys(TERMS, 0.0)
    for c in state.clusters.values():
        members = [state.servers[m] for m in c.members]
        missing = sum(not s.ready for s in members)
        # A cluster that cannot afford any loss counts a missing member double.
        raw["member_missing"] += missing / max(len(members) - c.quorum, 0.5)
        for component in {f for s in members for f in s.firmware}:
            versions = {s.firmware[component].version for s in members if component in s.firmware}
            raw["firmware_mismatch"] += len(versions) > 1
    for s in state.servers.values():
        if s.id not in written_off:
            raw["redundancy"] += sum(_redundancy_used(s, v) for v in s.volumes.values())
        raw["power"] += _power_risk(s)
        baseline = state.firmware_baseline.get(s.model, {})
        for f in s.firmware.values():
            raw["firmware_policy"] += f.version != baseline.get(f.component, f.version)
            raw["firmware_corrupt"] += f.status == "corrupt"
        admins = s.active_admins
        raw["admin_lost"] += not admins
        raw["unexpected_admin"] += sum(a.username not in s.approved_admins for a in admins)
    raw["workload_down"] = sum(
        w.desired == "running" and w.state != "running" for w in state.workloads.values()
    )
    terms = {name: policy.weights[name] * value for name, value in raw.items()}
    return RiskScore(total=sum(terms.values()), terms=terms)


def _redundancy_used(s: Server, v: Volume) -> float:
    if v.failed:
        # Unusable is worse than unprotected, unless the drives were erased for good.
        return 0.0 if all(d.erased for i in v.drive_ids if (d := s.drives[i]).usable) else 1.5
    if not v.has_data or not v.redundant_by_design:
        return 0.0
    full = v.but(unsynced=frozenset()).failures_left()
    return 1 - v.failures_left() / full


def _power_risk(s: Server) -> float:
    if len(s.psus) < 2:  # never had redundancy, or does not report its supplies
        return 0.0 if s.has_power else 2.0
    return 0.0 if s.power_redundant else (1.0 if s.has_power else 2.0)
