"""The model under test, what it costs, and a budget that cannot be exceeded.

Prices are USD per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing on
2026-12-21. A model without a price here is refused, because its cost could not be capped.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from agent import local

EFFORT = "medium"  # the same for all arms, and recorded with the results
MAX_TOKENS = 16_000  # per model call, thinking included


@dataclass(frozen=True)
class Price:
    input: float
    cache_write: float
    cache_read: float
    output: float


PRICES = {
    "claude-fable-5-2": Price(8, 10, 0.20, 40),
    "claude-opus-5-5": Price(4, 5, 0.20, 20),
    "claude-sonnet-5-5": Price(2, 2.50, 0.10, 10),
    # The rate for prompts over 100,000 tokens. Episodes stay below that, so this overestimates;
    # `cost` uses the lower rate when a prompt is short enough.
    "claude-haiku-5-5": Price(0.50, 0.625, 0.05, 2.50),
}
HAIKU_SHORT = Price(0.10, 0.125, 0.01, 0.50)
FREE = Price(0, 0, 0, 0)


def price(model: str) -> Price:
    return FREE if local.is_local(model) else PRICES[model]


def settings(model: str) -> str:
    """What is recorded next to the model with every episode."""
    return local.settings() if local.is_local(model) else EFFORT


class NotConfigured(Exception):
    pass


class BudgetExceeded(Exception):
    """The next model call could take the total over the cap."""


def configured_model() -> str:
    model = os.environ.get("LYAPUNOV_MODEL", "").strip()
    if not model:
        raise NotConfigured("Set LYAPUNOV_MODEL in .env; .env.example lists the options")
    if not local.is_local(model) and model not in PRICES:
        raise NotConfigured(f"No price is known for {model!r}. Known: {', '.join(PRICES)}")
    return model


def build_model(name: str, seed: int = 1) -> BaseChatModel:
    """The key comes from the environment. It is never read or logged here."""
    if local.is_local(name):
        return local.build(name, seed)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=name,
        max_tokens=MAX_TOKENS,
        max_retries=8,  # rate limits and server errors, with backoff
        default_request_timeout=600,
        output_config={"effort": EFFORT},
    )


def preflight(name: str) -> str:
    """Check that the model can be used, with a free request. Returns its exact id."""
    if local.is_local(name):
        try:
            return local.exact_id(name)
        except local.LocalModelError as e:
            raise NotConfigured(str(e)) from None
    import anthropic

    try:
        return anthropic.Anthropic(max_retries=2).models.retrieve(name).id
    except anthropic.AuthenticationError:
        raise NotConfigured("The API rejected the credentials.") from None
    except anthropic.NotFoundError:
        raise NotConfigured(f"This account has no access to {name}.") from None
    except anthropic.APIStatusError as e:
        raise NotConfigured(f"The API answered with status {e.status_code}.") from None
    except anthropic.APIConnectionError:
        raise NotConfigured("The API cannot be reached.") from None
    except (anthropic.AnthropicError, TypeError):
        raise NotConfigured("No credentials found. Put ANTHROPIC_API_KEY in .env.") from None


def tokens(usage: dict[str, Any]) -> dict[str, int]:
    """Split LangChain's usage into what is billed differently.

    Its `input_tokens` includes cached tokens. Cache writes are reported under `cache_creation` or,
    if the API breaks them down by lifetime, under the `ephemeral_*` keys with the former set to 0.
    """
    d = usage.get("input_token_details") or {}
    read = d.get("cache_read") or 0
    by_ttl = (d.get("ephemeral_5m_input_tokens") or 0) + (d.get("ephemeral_1h_input_tokens") or 0)
    write = by_ttl or d.get("cache_creation") or 0
    return {
        "input": usage["input_tokens"] - read - write,
        "cache_write": write,
        "cache_read": read,
        "output": usage["output_tokens"],
    }


def cost(model: str, t: dict[str, int]) -> float:
    p = price(model)
    if model == "claude-haiku-5-5" and t["input"] + t["cache_write"] + t["cache_read"] <= 100_000:
        p = HAIKU_SHORT
    return sum(t[k] * getattr(p, k) for k in ("input", "cache_write", "cache_read", "output")) / 1e6


class Budget:
    """Counts what was spent, across restarts, and reserves the worst case of calls in flight."""

    def __init__(self, cap_usd: float, ledger: Path) -> None:
        self.cap, self.ledger = cap_usd, ledger
        self.reserved = 0.0
        self.lock = threading.Lock()
        self.spent = 0.0
        if ledger.exists():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                self.spent += json.loads(line)["usd"]

    def reserve(self, usd: float) -> None:
        with self.lock:
            if self.spent + self.reserved + usd > self.cap:
                raise BudgetExceeded(
                    f"${self.spent:.2f} of ${self.cap:.2f} is spent, and ${self.reserved:.2f} is "
                    f"reserved for calls in flight; the next call could cost ${usd:.2f}"
                )
            self.reserved += usd

    def settle(self, reserved: float, spent: float, **about: Any) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += spent
            if spent:
                self.ledger.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"usd": round(spent, 8), **about}) + "\n")


class Meter(AgentMiddleware):
    """Checks the budget before every model call, and records tokens and cost after it."""

    def __init__(self, model: str, budget: Budget, episode: str) -> None:
        super().__init__()
        self.model, self.budget, self.episode = model, budget, episode
        self.used = dict.fromkeys(("input", "cache_write", "cache_read", "output"), 0)
        self.usd = 0.0
        self.calls = 0
        self.context_full = False  # a local model may have lost its oldest messages

    def worst_case(self, request: Any) -> float:
        """An upper bound: a token per two characters, everything written to the cache."""
        text = str(request.system_message) + str(request.messages)
        text += str([getattr(t, "args_schema", t) for t in request.tools])
        prompt = len(text) // 2 + 2_000
        p = price(self.model)
        return (prompt * p.cache_write + MAX_TOKENS * p.output) / 1e6

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        reserved = self.worst_case(request)
        self.budget.reserve(reserved)
        spent = 0.0
        try:
            response = await handler(request)
            for message in response.result:
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    t = tokens(usage)
                    if local.is_local(self.model) and sum(t.values()) > 0.98 * local.CONTEXT:
                        self.context_full = True
                    spent += cost(self.model, t)
                    for k, n in t.items():
                        self.used[k] += n
            self.calls += 1
            self.usd += spent
            return response
        except Exception as e:
            if getattr(e, "status_code", None) is None:
                spent = reserved  # no answer, but it may have been billed: assume the worst
            raise
        finally:
            self.budget.settle(reserved, spent, episode=self.episode, model=self.model)
