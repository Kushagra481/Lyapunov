"""Get the free model for the live benchmark: Qwen3.5-9B from Hugging Face, through Ollama.

    uv run python -m scripts.setup_local_model

Downloads about 6.6 GB. The repository also holds a vision part that the benchmark never uses. With
it the model does not fit into 8 GB of video memory, so a second entry without it is made from the
same weights.
"""

from __future__ import annotations

import re
import subprocess
import sys

SOURCE = "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M"
WEIGHTS = "sha256-03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
NAME = "qwen3.5-9b-text:q4_k_m"


def _ollama(*args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["ollama", *args], input=stdin, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return done.stdout


def text_only(modelfile: str) -> str:
    """Drop every FROM line but the one with the pinned weights."""
    lines = [x for x in modelfile.splitlines() if not x.startswith("#")]
    kept = [x for x in lines if not x.startswith("FROM ") or x.endswith(WEIGHTS)]
    if sum(x.startswith("FROM ") for x in kept) != 1:
        raise RuntimeError(
            "The model on Hugging Face has changed: the pinned weights are not in it"
        )
    return "\n".join(kept) + "\n"


def main() -> int:
    subprocess.run(["ollama", "pull", SOURCE], check=True)
    _ollama("create", NAME, "-f", "-", stdin=text_only(_ollama("show", "--modelfile", SOURCE)))
    digest = next(
        re.split(r"\s+", x)[1] for x in _ollama("list").splitlines() if x.startswith(NAME)
    )
    print(f"Ready: put LYAPUNOV_MODEL=ollama:{NAME} into .env (digest {digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
