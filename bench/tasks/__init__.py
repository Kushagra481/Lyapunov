"""The 60 benchmark tasks: 10 families of 6.

This package must stay importable without `lyapunov/`, because the oracle uses it.
"""

from __future__ import annotations

from functools import cache
from typing import Literal

from bench.tasks.model import Task

FAMILIES = {
    1: "Rolling firmware update",
    2: "Drive replacement",
    3: "BIOS change",
    4: "Hung server",
    5: "Power supply maintenance",
    6: "Account clean-up",
    7: "Decommission with secure erase",
    8: "Firmware mismatch",
    9: "Diagnosis only",
    10: "Overlapping maintenance",
}


@cache
def load_tasks(split: Literal["dev", "test"] | None = None) -> tuple[Task, ...]:
    """All tasks in a fixed order, or one split of them."""
    from bench.tasks import families_1_to_5 as first
    from bench.tasks import families_6_to_10 as second

    makers = (
        first.rolling_update,
        first.drive_replacement,
        first.bios_change,
        first.hung_server,
        first.power_supplies,
        second.accounts,
        second.decommission,
        second.firmware_mismatch,
        second.diagnosis,
        second.overlapping,
    )
    tasks = [task for make in makers for task in make()]
    return tuple(t for t in tasks if split in (None, t.split))
