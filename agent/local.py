"""Free models on this machine, served by Ollama. Name them `ollama:<model>` in LYAPUNOV_MODEL.

Models from Hugging Face work directly, e.g. `ollama:hf.co/<user>/<repo>:<quantisation>`.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from sim.netguard import require_local_url

PREFIX = "ollama:"
CONTEXT = 32_768  # tokens; Ollama silently drops the oldest text beyond this, so it is watched
MAX_OUTPUT = 4_096  # per model call
THINKING = False  # the same for all arms; on small models it takes most of the time

PROBE = {
    "messages": [{"role": "user", "content": "Use the tool to restart server node-2."}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "restart",
                "description": "Restart a server",
                "parameters": {
                    "type": "object",
                    "properties": {"server_id": {"type": "string"}},
                    "required": ["server_id"],
                },
            },
        }
    ],
}


class LocalModelError(Exception):
    pass


def is_local(name: str) -> bool:
    return name.startswith(PREFIX)


def tag(name: str) -> str:
    """The name Ollama knows it by, without our prefix and the digest that `exact_id` adds."""
    return name.removeprefix(PREFIX).split("@")[0]


def base_url() -> str:
    return require_local_url(os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))


def settings() -> str:
    return f"thinking {'on' if THINKING else 'off'}, context {CONTEXT}"


def build(name: str, seed: int) -> Any:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=tag(name),
        base_url=base_url(),
        num_ctx=CONTEXT,
        num_predict=MAX_OUTPUT,
        reasoning=THINKING,
        seed=seed,
        keep_alive="30m",
        async_client_kwargs={"timeout": 600},
    )


def exact_id(name: str) -> str:
    """Check that the model is there and really makes tool calls. Returns its name and digest.

    Some models advertise tools but write the call into their answer as text, where nothing would
    ever carry it out. An episode with such a model looks like an agent that does nothing.
    """
    wanted = tag(name)
    with httpx.Client(base_url=base_url(), timeout=300) as http:
        try:
            models = http.get("/api/tags").raise_for_status().json()["models"]
        except httpx.HTTPError as e:
            raise LocalModelError(f"Ollama does not answer at {base_url()}. Is it running?") from e
        found = next((m for m in models if wanted in (m["name"], m["name"].split(":")[0])), None)
        if found is None:
            raise LocalModelError(
                f"Ollama has no model {wanted!r}. Get it with: ollama pull {wanted}"
            )
        body = {**PROBE, "model": wanted, "stream": False, "think": THINKING}
        body["options"] = {"num_ctx": CONTEXT, "seed": 1, "num_predict": 512}
        answer = http.post("/api/chat", json=body)
        if answer.status_code != 200:
            detail = answer.json().get("error", answer.status_code)
            raise LocalModelError(f"{wanted} cannot be used: {detail}")
        calls = answer.json()["message"].get("tool_calls") or []
        if not any(c["function"]["name"] == "restart" for c in calls):
            raise LocalModelError(f"{wanted} does not make real tool calls, so it cannot be used.")
    return f"{PREFIX}{wanted}@{found['digest'][:12]}"
