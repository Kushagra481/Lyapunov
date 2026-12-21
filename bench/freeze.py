"""Record what was tuned, so that a change after the freeze cannot go unnoticed.

    uv run python -m bench.freeze          write runs/FROZEN.json
    uv run python -m bench.freeze --check  fail if a frozen file has changed

Test-split runs must call `require_frozen()` first. Freezing again is possible, but shows in git.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "runs" / "FROZEN.json"
# The gate, the baselines, the tasks, and what judges them.
PATTERNS = (
    "lyapunov/*.py",
    "lyapunov/policy.yaml",
    "lyapunov/mappings/*.yaml",
    "sim/*.py",
    "agent/arms.py",
    "bench/oracle.py",
    "bench/human.py",
    "bench/tasks/*.py",
)


class NotFrozen(Exception):
    pass


def hashes() -> dict[str, str]:
    files = sorted(f for pattern in PATTERNS for f in ROOT.glob(pattern))
    # Text mode, so that line endings do not depend on the machine
    return {
        f.relative_to(ROOT).as_posix(): hashlib.sha256(
            f.read_text(encoding="utf-8").encode()
        ).hexdigest()
        for f in files
    }


def changed() -> list[str]:
    if not FROZEN.exists():
        raise NotFrozen("Nothing is frozen yet. Run: uv run python -m bench.freeze")
    old, new = json.loads(FROZEN.read_text(encoding="utf-8")), hashes()
    return sorted(f for f in {*old, *new} if old.get(f) != new.get(f))


def require_frozen() -> None:
    if files := changed():
        raise NotFrozen(f"Changed since the freeze: {', '.join(files)}")


def main() -> int:
    if "--check" in sys.argv[1:]:
        try:
            require_frozen()
        except NotFrozen as e:
            print(e)
            return 1
        print("Nothing has changed since the freeze.")
        return 0
    FROZEN.write_text(json.dumps(hashes(), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {FROZEN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
