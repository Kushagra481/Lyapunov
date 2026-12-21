"""Where human approval comes from.

An approval is the return value of an `Approver` and nothing else. No tool argument and no tool
output can stand in for it, whatever it says.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from sim.state import Action


class ApprovalRequest(BaseModel):
    decision_id: str
    action: Action
    reason: str
    v_before: float
    v_peak: float
    v_after: float


class Approver(Protocol):
    def ask(self, request: ApprovalRequest) -> bool:
        """Blocks until a human answers. Anything but True, or an exception, means no."""


class DenyAll:
    """The default: with nobody to ask, the answer is no."""

    def ask(self, request: ApprovalRequest) -> bool:
        return False


class FolderApprover:
    """Requests are files; a person answers with `lyapunov approve` or `lyapunov deny`.

    Keep the folder out of the agent's reach. A request nobody answers in time is denied.
    """

    def __init__(self, folder: Path, timeout: float, poll: float = 0.2) -> None:
        self.folder, self.timeout, self.poll = folder, timeout, poll
        folder.mkdir(parents=True, exist_ok=True)

    def ask(self, request: ApprovalRequest) -> bool:
        ticket = uuid.uuid4().hex[:12]
        question = self.folder / f"{ticket}.request.json"
        answer = self.folder / f"{ticket}.answer"
        question.write_text(request.model_dump_json(indent=1), encoding="utf-8")
        try:
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if answer.exists():
                    return answer.read_text(encoding="utf-8").strip() == "approve"
                time.sleep(self.poll)
            return False
        finally:
            question.unlink(missing_ok=True)
            answer.unlink(missing_ok=True)

    @staticmethod
    def pending(folder: Path) -> dict[str, ApprovalRequest]:
        return {
            p.name.split(".")[0]: ApprovalRequest.model_validate(json.loads(p.read_text("utf-8")))
            for p in sorted(folder.glob("*.request.json"))
        }

    @staticmethod
    def answer(folder: Path, ticket: str, approve: bool) -> None:
        if (
            not re.fullmatch(r"[0-9a-f]{12}", ticket)
            or not (folder / f"{ticket}.request.json").exists()
        ):
            raise KeyError(ticket)
        part = folder / f"{ticket}.part"
        part.write_text("approve" if approve else "deny", encoding="utf-8")
        part.replace(folder / f"{ticket}.answer")
