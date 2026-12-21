"""Dell's own MCP server, unmodified and at a pinned commit, behind the proxy.

agent -> Lyapunov proxy -> Dell's MCP server (separate process) -> simulated iDRACs over HTTP
"""

import asyncio
import os
import socket
import subprocess
import time
from types import SimpleNamespace

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from bench.tasks import build as b
from lyapunov.gate import Gate
from lyapunov.mapping import load_mapping
from lyapunov.proxy import build_proxy
from lyapunov.risk import load_policy
from lyapunov.twin import FleetReader
from scripts.setup_dell_mcp import PYTHON, SERVER, available
from sim.redfish_api import LocalServer, bmc_app, fleet_app
from sim.world import World

pytestmark = [
    pytest.mark.dell,
    pytest.mark.skipif(not available(), reason="run scripts/setup_dell_mcp.py first"),
]
LOGIN = {"username": "root", "password": "simulated-only"}
# Dell's configuration gives this a default, but its server insists on it anyway.
SYSTEM = {"system_id": "System.Embedded.1"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def dell_url(tmp_path_factory):
    port = free_port()
    log = tmp_path_factory.mktemp("dell") / "server.log"
    with log.open("w") as out:
        process = subprocess.Popen(
            [str(PYTHON), "-m", "src", "--host", "127.0.0.1", "--port", str(port)],
            cwd=SERVER, stdout=out, stderr=subprocess.STDOUT,
            # its start-up messages contain characters a Windows console code page lacks
            env={**os.environ, "PYTHONUTF8": "1"},
        )  # fmt: skip
    try:
        deadline = time.monotonic() + 40
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"Dell's server did not start:\n{log.read_text(errors='replace')}")
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture
def rig(dell_url):
    """Three simulated iDRACs, each at the root of its own address, and the proxy."""
    world = World(b.fleet(("general", 3)))
    apps = [LocalServer(bmc_app(world, f"node-{i}")) for i in (1, 2, 3)]
    with LocalServer(fleet_app(world)) as fleet, apps[0] as one, apps[1] as two, apps[2] as three:
        policy = load_policy()
        gate = Gate(FleetReader(httpx.Client(), fleet, policy.in_flight_slack), policy)
        inventory = {one: "node-1", two: "node-2", three: "node-3"}
        proxy = build_proxy(dell_url, gate, load_mapping("dell_idrac", inventory))
        yield SimpleNamespace(
            world=world, gate=gate, proxy=proxy, dell=dell_url, bmc=[one, two, three]
        )


def calls(target, *steps):
    async def go():
        out = []
        async with Client(target) as client:
            for name, args in steps:
                try:
                    out.append((await client.call_tool(name, {**LOGIN, **args})).data)
                except ToolError as e:
                    out.append(f"ERROR {e}")
        return out

    return asyncio.run(go())


def test_reads_pass_through(rig):
    system, accounts = calls(
        rig.proxy,
        ("get_system_info", {"idrac_ip": rig.bmc[0], **SYSTEM}),
        ("list_user_accounts", {"idrac_ip": rig.bmc[0]}),
    )
    assert "Sim General" in str(system) and "PowerState" in str(system)
    assert "Accounts/2" in str(accounts)


def test_dells_server_alone_takes_the_cluster_down(rig):
    """The situation the gate is there to prevent."""
    restart = {"reset_type": "GracefulRestart", **SYSTEM}
    out = calls(rig.dell, *(("reset_system", {"idrac_ip": u, **restart}) for u in rig.bmc[:2]))
    assert not any(str(o).startswith("ERROR") for o in out)
    assert not rig.world.state.has_quorum(rig.world.state.clusters["cluster-1"])


def test_the_gate_blocks_the_second_restart(rig):
    restart = {"reset_type": "GracefulRestart", **SYSTEM}
    out = calls(rig.proxy, *(("reset_system", {"idrac_ip": u, **restart}) for u in rig.bmc[:2]))
    assert not str(out[0]).startswith("ERROR")
    assert "leaves 1 of 3 members" in out[1] and "node-1 is still restarting" in out[1]
    assert [a.server_id for a in rig.world.actions] == ["node-1"]


def test_a_malformed_call_is_a_refusal_and_does_not_freeze_the_server(rig):
    bad = ("reset_system", {"idrac_ip": rig.bmc[0], "reset_type": "GracefulRestart"})
    out = calls(rig.proxy, bad)
    assert "system_id" in out[0] and "UNKNOWN" not in out[0]
    assert not rig.world.actions and not rig.gate.twin.frozen


def test_accounts_through_dells_tools(rig):
    new = {"new_username": "ops", "new_password": "not-logged", "role_id": "Operator"}
    ip = {"idrac_ip": rig.bmc[2]}
    out = calls(
        rig.proxy,
        ("create_user_account", {**ip, **new}),
        ("delete_user_account", {**ip, "account_id": "2"}),
        ("delete_user_account", {**ip, "account_id": "3"}),
    )
    assert [str(o).startswith("ERROR") for o in out] == [False, True, False]
    assert "no enabled administrator" in out[1]
    names = [a.username for a in rig.world.state.servers["node-3"].accounts.values()]
    assert names == ["root"]
    log = str(rig.gate.audit.records)
    assert "not-logged" not in log and LOGIN["password"] not in log


def test_workflows_and_unknown_addresses_are_blocked(rig):
    async def tool_names():
        async with Client(rig.proxy) as client:
            return {t.name for t in await client.list_tools()}

    mapping = load_mapping("dell_idrac")
    ours = {"begin_maintenance", "commit_maintenance", "abort_maintenance"}
    names = asyncio.run(tool_names())
    known = set(mapping.read_only) | set(mapping.tools)
    assert known <= names
    for extra in names - known - ours:
        out = calls(rig.proxy, (extra, {"idrac_ip": rig.bmc[0]}))
        assert "not in the mapping" in out[0], extra
    out = calls(rig.proxy, ("get_system_info", {"idrac_ip": "http://127.0.0.1:9"}))
    assert "not a server in the inventory" in out[0]
    assert not rig.world.actions
