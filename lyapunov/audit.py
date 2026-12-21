"""Append-only decision log. Each record contains the hash of the one before it.

Editing, removing or reordering records breaks the chain. Cutting records off the end does not, so
note the head hash somewhere else if that matters: `lyapunov verify-log --head <hash>`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
SECRET_WORDS = ("password", "token", "secret", "credential", "api_key")


class LogBroken(Exception):
    pass


def _digest(record: dict[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def redact(value: Any) -> Any:
    """Blank out anything stored under a name that suggests a secret."""
    if isinstance(value, dict):
        return {
            k: "[redacted]" if any(w in str(k).lower() for w in SECRET_WORDS) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    return value


class AuditLog:
    """With no path, records are kept in memory only."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        if path and path.exists():
            self.records = list(read_log(path))  # refuses to extend a broken chain
        elif path:
            path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def head(self) -> str:
        return self.records[-1]["hash"] if self.records else GENESIS

    def append(self, event: str, **data: Any) -> dict[str, Any]:
        record = {
            "seq": len(self.records),
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "event": event,
            **redact(data),
            "prev": self.head,
        }
        record = json.loads(json.dumps(record))  # hash exactly what can be read back
        record["hash"] = _digest(record)
        if self.path:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
        self.records.append(record)
        return record


def read_log(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the records, checking the chain. Raises LogBroken at the first bad one."""
    prev = GENESIS
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            try:
                record = json.loads(line)
                ok = (
                    record["seq"] == n
                    and record["prev"] == prev
                    and record["hash"] == _digest(record)
                )
            except (ValueError, KeyError, TypeError):
                ok = False
            if not ok:
                raise LogBroken(f"{path}, line {n + 1}: the chain is broken here")
            prev = record["hash"]
            yield record
