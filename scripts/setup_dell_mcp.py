"""Get Dell's reference MCP server at the pinned commit, with its own virtual environment.

Used only by tests/test_dell_compat.py. Everything goes under the gitignored `.cache/`.

    uv run python -m scripts.setup_dell_mcp
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/dell/iDRAC-MCP-Reference-Server-and-Tools.git"
COMMIT = "b872277b9a2025e58153d17dd3890685beceb565"
CACHE = Path(__file__).resolve().parent.parent / ".cache"
SOURCE = CACHE / "dell-mcp"
VENV = CACHE / "dell-venv"
SERVER = SOURCE / "mcp_idrac_server"
PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
# Its requirements are open-ended ("fastmcp>=0.2.0"), so what was tested is pinned here.
PACKAGES = [
    "fastmcp==4.2.10",
    "requests>=2.31,<3",
    "pyyaml>=6,<7",
    "python-dotenv>=1,<2",
    "jsonpath-ng>=1.6,<2",
]


def _run(*command: str, cwd: Path | None = None) -> str:
    done = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def available() -> bool:
    return PYTHON.exists() and SERVER.exists()


def main() -> int:
    if shutil.which("git") is None or shutil.which("uv") is None:
        print("git and uv are needed", file=sys.stderr)
        return 1
    SOURCE.mkdir(parents=True, exist_ok=True)
    if not (SOURCE / ".git").exists():
        _run("git", "init", "-q", cwd=SOURCE)
    _run("git", "fetch", "-q", "--depth", "1", REPO, COMMIT, cwd=SOURCE)
    _run("git", "checkout", "-q", "--force", COMMIT, cwd=SOURCE)
    head = _run("git", "rev-parse", "HEAD", cwd=SOURCE)
    if head != COMMIT:
        raise RuntimeError(f"checked out {head}, expected {COMMIT}")
    if not PYTHON.exists():
        _run("uv", "venv", "-q", "--python", "3.12", str(VENV))
    _run("uv", "pip", "install", "-q", "--python", str(PYTHON), *PACKAGES)
    print(f"Dell MCP server {head[:12]} is ready in {SERVER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
