import json
from urllib.parse import urljoin

import httpx
import pytest
from fastapi.testclient import TestClient

from sim.faults import ExternalEvent, FlashFails, JobHangs, LostResponse, NoBoot, StaleState
from sim.netguard import NotLocal, require_local_bind, require_local_url
from sim.redfish_api import (
    ACCOUNTS,
    CHASSIS,
    JOBS,
    MANAGER,
    STORAGE,
    SYSTEM,
    LocalServer,
    bmc_app,
    build_tree,
    fleet_app,
)
from sim.seeds import FIXTURES, build_fleet, make_server
from sim.state import BIOS
from sim.transitions import Event
from sim.world import World

NODE = "/nodes/node-1/redfish/v1"


@pytest.fixture
def world() -> World:
    fleet = build_fleet(6)
    spec = FIXTURES["general"]
    return World(
        fleet.put_server(make_server("node-1", spec)).put_server(make_server("node-2", spec))
    )


@pytest.fixture
def api(world) -> TestClient:
    return TestClient(fleet_app(world))


def wait(api, minutes=60):
    assert api.post("/sim/v1/wait", json={"minutes": minutes}).status_code == 200


def reset(api, kind, node="node-1"):
    path = f"/nodes/{node}/redfish/v1/{SYSTEM}/Actions/ComputerSystem.Reset"
    return api.post(path, json={"ResetType": kind})


def test_every_link_leads_somewhere(world):
    server = world.state.servers["node-1"]
    tree = build_tree(world.state, server, "", 0)

    def links(body):
        if isinstance(body, dict):
            for k, v in body.items():
                if k in ("@odata.id", "target"):
                    yield v
                else:
                    yield from links(v)
        elif isinstance(body, list):
            for item in body:
                yield from links(item)

    for body in tree.values():
        for target in links(body):
            path = target.removeprefix("/redfish/v1").strip("/").split("/Actions/")[0]
            assert path in tree, target


def test_reset_changes_the_reported_power_state(api):
    assert api.get(f"{NODE}/{SYSTEM}").json()["PowerState"] == "On"
    assert reset(api, "ForceOff").status_code == 200
    assert api.get(f"{NODE}/{SYSTEM}").json()["PowerState"] == "Off"
    nodes = {n["id"]: n for n in api.get("/cluster/v1/nodes").json()["nodes"]}
    assert not nodes["node-1"]["heartbeat"] and nodes["node-2"]["heartbeat"]


def test_reading_never_moves_the_clock(api):
    reset(api, "GracefulRestart")
    for _ in range(20):
        assert api.get(f"{NODE}/{SYSTEM}").json()["PowerState"] == "PoweringOff"
    assert api.get("/sim/v1/clock").json() == {"minute": 0}


def test_firmware_update_job(api):
    images = api.get(f"{NODE}/UpdateService").json()["Oem"]["LyapunovSim"]["Images"]
    r = api.post(
        f"{NODE}/UpdateService/Actions/UpdateService.SimpleUpdate",
        json={"ImageURI": images[BIOS][1], "@Redfish.OperationApplyTime": "Immediate"},
    )
    assert r.status_code == 202
    job = r.headers["Location"]
    assert api.get(job).json()["JobState"] == "Downloading"
    wait(api)
    assert api.get(job).json()["JobState"] == "Completed"
    assert api.get(f"{NODE}/{SYSTEM}").json()["BiosVersion"] == images[BIOS][1].rsplit("/", 1)[-1]


def test_drive_replacement_and_rebuild(api, world):
    drive = f"{NODE}/{STORAGE}/Drives/Disk.Bay.0"
    volume = f"{NODE}/{STORAGE}/Volumes/Data"
    r = api.post("/sim/v1/technician/node-1/replace-drive", json={"drive_id": "Disk.Bay.0"})
    assert r.status_code == 202
    assert api.get(drive).json()["Status"]["State"] == "Absent"
    assert api.get(volume).json()["Status"]["Health"] == "Warning"
    wait(api)
    assert api.get(volume).json()["Status"]["Health"] == "OK"
    kinds = {j["JobType"] for j in api.get(f"{NODE}/{JOBS}?$expand=*").json()["Members"]}
    assert kinds == {"drive_replacement", "rebuild"}


def test_erase_and_initialise(api):
    r = api.post(f"{NODE}/{STORAGE}/Drives/Disk.Bay.0/Actions/Drive.SecureErase")
    assert r.status_code == 202
    r = api.post(f"{NODE}/{STORAGE}/Volumes/Boot/Actions/Volume.Initialize", json={})
    assert r.status_code == 200
    assert api.get(f"{NODE}/{STORAGE}/Volumes/Boot").json()["Oem"]["LyapunovSim"]["DataLost"]


def test_accounts_and_no_password_is_kept(api, world):
    new = {"UserName": "alice", "Password": "s3cret-value", "RoleId": "Operator"}
    assert api.post(f"{NODE}/{ACCOUNTS}", json=new).status_code == 200
    accounts = api.get(f"{NODE}/{ACCOUNTS}?$expand=*($levels=1)").json()["Members"]
    alice = next(a for a in accounts if a["UserName"] == "alice")
    path = f"{NODE}/{ACCOUNTS}/{alice['Id']}"
    assert api.patch(path, json={"Enabled": False}).status_code == 200
    assert api.get(path).json()["Enabled"] is False
    assert api.delete(path).status_code == 200
    assert api.get(path).status_code == 404
    assert "s3cret-value" not in json.dumps([a.model_dump() for a in world.actions])


def test_bios_settings_and_job_cancel(api):
    settings = f"{NODE}/{SYSTEM}/Bios/Settings"
    r = api.patch(settings, json={"Attributes": {"LogicalProc": "Disabled"}})
    assert r.status_code == 202
    assert api.get(settings).json()["Attributes"] == {"LogicalProc": "Disabled"}
    assert api.delete(r.headers["Location"]).status_code == 200
    assert api.get(settings).json()["Attributes"] == {}


def test_cluster_actions(api):
    assert api.post("/cluster/v1/nodes/node-1/drain").status_code == 200
    work = api.get("/cluster/v1/workloads").json()["workloads"]
    assert "node-1" not in {w["server_id"] for w in work}
    assert api.post("/cluster/v1/nodes/node-1/leave").status_code == 200
    assert api.get("/cluster/v1/clusters").json()["clusters"][0]["members"] == ["node-2", "node-3"]


def test_expand_inlines_children(api):
    storage = api.get(f"{NODE}/{SYSTEM}/Storage?$expand=*($levels=2)").json()
    drives = storage["Members"][0]["Drives"]
    assert drives[0]["HotPluggable"] is False


def test_errors_have_the_right_status(api, world):
    assert reset(api, "Explode").status_code == 400
    assert reset(api, "On").status_code == 409
    assert api.get("/nodes/node-99/redfish/v1").status_code == 404
    assert api.get(f"{NODE}/Nope").status_code == 404
    assert api.post(f"{NODE}/Nope", json={}).status_code == 404
    assert api.post(f"{NODE}/{ACCOUNTS}", content=b"[1]").status_code == 400
    assert api.post(f"{NODE}/{ACCOUNTS}", content=b"{oops").status_code == 400
    api.post(f"{NODE}/{MANAGER}/Actions/Manager.Reset", json={"ResetType": "GracefulRestart"})
    assert api.get(f"{NODE}/{SYSTEM}").status_code == 503
    wait(api, 5)
    assert api.delete(f"{NODE}/{ACCOUNTS}/2").status_code == 200
    assert reset(api, "ForceOff").status_code == 403


def test_lost_response_is_a_504(world):
    api = TestClient(fleet_app(World(world.state, [LostResponse(nth=0)])))
    assert reset(api, "ForceOff").status_code == 504
    assert api.get(f"{NODE}/{SYSTEM}").json()["PowerState"] == "Off"


def everything(world: World) -> str:
    api = TestClient(fleet_app(world))
    out = [api.get(f"/cluster/v1/{p}").text for p in ("clusters", "workloads", "nodes")]
    for sid, server in world.state.servers.items():
        paths = build_tree(world.state, server, "", 0)
        out += [api.get(f"/nodes/{sid}/redfish/v1/{p}").text for p in paths]
    return "\n".join(out)


def test_hidden_faults_do_not_show_in_the_api(world):
    waiting = [
        NoBoot(server_id="node-1"),
        FlashFails(server_id="node-1", component=BIOS),
        JobHangs(server_id="node-1", job_kind="firmware_update"),
        ExternalEvent(event=Event(kind="os_hung", server_id="node-1"), at=9),
        LostResponse(nth=3),
    ]
    assert everything(World(world.state, waiting)) == everything(World(world.state))


def test_stale_bmc_reports_the_old_state_until_reset(world):
    event = Event(kind="drive_failed", server_id="node-1", target="Disk.Bay.0")
    start = world.state.but(clock=90)
    api = TestClient(fleet_app(World(start, [StaleState(event=event, as_of=20)])))
    drive = f"{NODE}/{STORAGE}/Drives/Disk.Bay.0"

    def age():
        times = api.get(f"{NODE}/{MANAGER}").json()["Oem"]["LyapunovSim"]
        return times["ClockMinute"] - times["DataAsOfMinute"]

    assert age() == 70
    assert api.get(drive).json()["Status"]["Health"] == "OK"
    api.post(f"{NODE}/{MANAGER}/Actions/Manager.Reset", json={"ResetType": "GracefulRestart"})
    wait(api, 5)
    assert api.get(drive).json()["Status"]["Health"] == "Critical"
    assert age() == 0


def test_bmc_app_over_real_http_with_a_root_only_client(world):
    """Dell's MCP client builds URLs with urljoin, which drops any path in the base URL."""
    with LocalServer(bmc_app(world, "node-2")) as url:
        system = httpx.get(urljoin(url, f"redfish/v1/{SYSTEM}")).json()
        assert system["@odata.id"] == f"/redfish/v1/{SYSTEM}"
        target = system["Actions"]["#ComputerSystem.Reset"]["target"]
        assert httpx.post(urljoin(url, target), json={"ResetType": "ForceOff"}).status_code == 200
        assert httpx.get(f"{url}/cluster/v1/nodes").status_code == 404
        supplies = f"{url}/redfish/v1/{CHASSIS}/PowerSubsystem/PowerSupplies"
        assert httpx.get(supplies).json()["Members@odata.count"] == 2
    assert world.state.servers["node-2"].power == "Off"


@pytest.mark.parametrize(
    "url",
    ["http://localhost:8000", "https://127.0.0.1/redfish", "http://[::1]:80", "http://world:8000"],
)
def test_local_urls_are_allowed(url):
    assert require_local_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.10",
        "https://10.0.0.5:443",
        "http://idrac01",
        "http://localhost.example.com",
        "http://localhost@10.0.0.5",
        "http://user:pw@localhost",
        "ftp://localhost",
        "localhost:8000",
        "http://0.0.0.0",
        "",
    ],
)
def test_everything_else_is_refused(url):
    with pytest.raises(NotLocal):
        require_local_url(url)


def test_listening_on_all_interfaces_needs_our_container(monkeypatch):
    monkeypatch.delenv("LYAPUNOV_IN_DOCKER", raising=False)
    with pytest.raises(NotLocal):
        require_local_bind("0.0.0.0")
    monkeypatch.setenv("LYAPUNOV_IN_DOCKER", "1")
    assert require_local_bind("0.0.0.0") == "0.0.0.0"
