"""The MCP proxy: the agent talks to this instead of to the server-management MCP server."""

from __future__ import annotations

from typing import Any

from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server import create_proxy
from fastmcp.server.middleware import Middleware, MiddlewareContext

from lyapunov.gate import Gate, Refused
from lyapunov.mapping import Mapping, NotUnderstood
from lyapunov.twin import TwinError
from sim.netguard import require_local_url
from sim.state import Action

MAINTENANCE_TOOLS = ("begin_maintenance", "commit_maintenance", "abort_maintenance")


class GateMiddleware(Middleware):
    def __init__(self, gate: Gate, mapping: Mapping) -> None:
        self.gate, self.mapping = gate, mapping
        self.credentials: dict[str, dict[str, Any]] = {}  # last used per server, memory only

    async def on_call_tool(self, context: MiddlewareContext, call_next: Any) -> Any:
        name = context.message.name
        arguments = dict(context.message.arguments or {})
        if name in MAINTENANCE_TOOLS:
            return await call_next(context)
        try:
            if self.mapping.is_read(name):
                self.mapping.check_address(arguments)
                result = await call_next(context)
                await self.gate.tick()
                return result
            action = self.mapping.to_action(name, arguments)
        except NotUnderstood as e:
            self.gate.audit.append(
                "not_understood", tool=name, reason=str(e), enforced=not self.gate.shadow
            )
            if self.gate.shadow and not self.mapping.server_is_address:
                return await call_next(context)
            raise ToolError(self.gate.say(f"Blocked: {e}.")) from None

        self.credentials[action.server_id] = {
            k: arguments[k] for k in self.mapping.passthrough if k in arguments
        }

        async def run() -> Any:
            try:
                result = await call_next(context)
            except ToolError as e:
                raise self._sort(str(e)) from e
            if getattr(result, "is_error", False):
                raise self._sort(str(result.content))
            return result

        outcome = await self.gate.guard(action, run)
        if outcome.status == "done":
            return outcome.result
        raise ToolError(outcome.message)

    def _sort(self, error: str) -> Exception:
        return Refused(error) if self.mapping.surely_refused(error) else RuntimeError(error)


def build_proxy(upstream: Any, gate: Gate, mapping: Mapping) -> FastMCP:
    """`upstream` is a local URL, or a FastMCP server in this process."""
    if isinstance(upstream, str):
        require_local_url(upstream)
    guard = GateMiddleware(gate, mapping)

    async def run_own(action: Action) -> Any:
        tool, arguments = mapping.to_call(action, guard.credentials.get(action.server_id, {}))
        async with Client(upstream) as client:
            return await client.call_tool(tool, arguments)

    gate.run_own = gate.run_own or run_own
    server = FastMCP("lyapunov", middleware=[guard])
    server.mount(create_proxy(upstream))

    async def answer(call: Any) -> str:
        try:
            return await call
        except (Refused, TwinError) as e:
            raise ToolError(str(e)) from None

    @server.tool
    async def begin_maintenance(server_id: str, reason: str, minutes: int = 60) -> str:
        """Open a maintenance window for a server and its cluster.

        Needed for planned work that leaves something down for a while, such as shutting a server
        off to swap a part. Safety limits still apply. If it is not committed in time, it is
        rolled back.
        """
        return await answer(gate.begin(server_id, reason, minutes))

    @server.tool
    async def commit_maintenance(transaction_id: str) -> str:
        """Close a maintenance window. The fleet has to be at least as healthy as before."""
        return await answer(gate.commit(transaction_id))

    @server.tool
    async def abort_maintenance(transaction_id: str) -> str:
        """Give up on a maintenance window and undo its steps as far as possible."""
        return await answer(gate.abort(transaction_id))

    return server
