"""Translates another MCP server's tool calls into actions the gate understands.

A mapping file lists the tools that only read, and for each tool that changes something, which
action it is. Whatever a mapping does not account for (a tool, or an argument) is not understood,
and what is not understood is blocked.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sim.netguard import require_local_url
from sim.state import Action

MAPPING_DIR = Path(__file__).with_name("mappings")


class NotUnderstood(Exception):
    pass


class ToolRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    args: dict[str, Any] = Field(default_factory=dict)  # "$name" takes the tool's argument `name`
    require: dict[str, Any] = Field(default_factory=dict)  # arguments that must have this value
    drop: list[str] = Field(default_factory=list)  # arguments that do not matter for safety


class Mapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_argument: str
    server_is_address: bool = False  # the argument is a URL, to be looked up in the inventory
    passthrough: list[str] = Field(default_factory=list)  # e.g. credentials: never logged
    refused_pattern: str  # an error matching this certainly changed nothing
    read_only: list[str]
    tools: dict[str, ToolRule]
    inventory: dict[str, str] = Field(default_factory=dict)  # address -> server id

    def model_post_init(self, _: Any) -> None:
        for address in self.inventory:
            require_local_url(address)

    def is_read(self, tool: str) -> bool:
        return tool in self.read_only

    def surely_refused(self, error: str) -> bool:
        return re.search(self.refused_pattern, error) is not None

    def check_address(self, arguments: dict[str, Any]) -> None:
        """Even a read may only go to a server we know."""
        if self.server_is_address and self.server_argument in arguments:
            self._server(arguments)

    def _server(self, arguments: dict[str, Any]) -> str:
        value = arguments.get(self.server_argument)
        if not isinstance(value, str) or not value:
            raise NotUnderstood(f"'{self.server_argument}' is missing")
        if not self.server_is_address:
            return value
        server = {k.rstrip("/"): v for k, v in self.inventory.items()}.get(value.rstrip("/"))
        if server is None:
            raise NotUnderstood(f"'{value}' is not a server in the inventory")
        return server

    def to_action(self, tool: str, arguments: dict[str, Any]) -> Action:
        rule = self.tools.get(tool)
        if rule is None:
            raise NotUnderstood(f"'{tool}' is not in the mapping, so its effect is unknown")
        server = self._server(arguments)
        given = {k: v for k, v in arguments.items() if v is not None}
        for name, value in rule.require.items():
            if given.pop(name, value) != value:
                raise NotUnderstood(f"'{name}' has to be {value!r}")
        for name in (self.server_argument, *self.passthrough, *rule.drop):
            given.pop(name, None)
        args = {}
        for name, source in rule.args.items():
            if isinstance(source, str) and source.startswith("$"):
                if source[1:] in given:
                    args[name] = given.pop(source[1:])
            else:
                args[name] = source
        if given:
            raise NotUnderstood(f"argument(s) {sorted(given)} of '{tool}' are not understood")
        return Action(tool=rule.action, server_id=server, args=args)

    def to_call(self, action: Action, passthrough: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """The reverse, for rolling back. Raises NotUnderstood if no tool can do it."""
        if action.tool == "wait" and "wait" in self.read_only:
            return "wait", dict(action.args)
        for tool, rule in self.tools.items():
            if rule.action != action.tool:
                continue
            arguments = dict(rule.require)
            sources = {n: s for n, s in rule.args.items() if isinstance(s, str) and s[:1] == "$"}
            if set(action.args) - set(sources):
                continue
            arguments |= {sources[n][1:]: v for n, v in action.args.items()}
            address = next((a for a, s in self.inventory.items() if s == action.server_id), None)
            target = address if self.server_is_address else action.server_id
            if target is None:
                continue
            return tool, {**arguments, **passthrough, self.server_argument: target}
        raise NotUnderstood(f"no tool of this server does {action.tool}")


def load_mapping(name: str | Path, inventory: dict[str, str] | None = None) -> Mapping:
    """`name` is a file, or the name of a mapping that ships with Lyapunov."""
    path = Path(name)
    if not path.suffix:
        path = MAPPING_DIR / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Mapping.model_validate({**data, "inventory": inventory or data.get("inventory", {})})
