"""Run Studio and MCP against a tiny model without opening a port or touching user assets."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from openhuman.studio_app import metacha
from openhuman.studio_app.server import _pack_mesh_binary


class Model:
    size = "Height"
    specs = {key: SimpleNamespace(kind="length") for key in ("Height", "Waist")}
    presets = ["mean"]
    baselines = {"mean": {"measurements": {"Height": 2., "Waist": 1.}}}
    limits = {"mean": {"measure/Height": (1., 3.), "measure/Waist": (.8, 1.2),
                       "face/eye_l/x": (-.1, .1), "face/eye_r/x": (-.1, .1), "face/nose/x": (-.1, .1)}}
    body = SimpleNamespace(archetype=SimpleNamespace(faces=[[0, 1, 2]]))

    def __init__(self, path):
        self.version = int((path / "version").read_text())

    def peer(self, name):
        return {"face/eye_l/x": "face/eye_r/x", "face/eye_r/x": "face/eye_l/x"}.get(name)

    def center(self, preset, name):
        return self.baselines[preset]["measurements"].get(name[8:], 0.)

    def evaluate(self, preset, values, symmetric):
        m = {n: values.get("measure/"+n, v) for n, v in self.baselines[preset]["measurements"].items()}
        return dict(vertices=np.eye(3)*self.version, world_joints=np.zeros((1, 3)),
                    measurements=m, scale=m["Height"]/2)

    def quality(self, preset, result, values):
        return dict(reversed=int(values.get("face/eye_l/x", 0) > .08), crossings=0,
                    max_error_mm=0., semantic_error=0.)

    def valid(self, q):
        return not q["reversed"]


def publish(path, key, version):
    folder = path / key / "models"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "editor.json").write_text('{"kind":"creature","bounds":{}}')
    (folder / "version").write_text(str(version))


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(metacha, "NeutralEditor", Model)
    monkeypatch.setattr(metacha, "describe", lambda model: {"version": model.version})
    publish(tmp_path, "one", 1)
    app = FastAPI()
    app.include_router(metacha.metacha_routes(metacha.discover(tmp_path), _pack_mesh_binary, tmp_path, tmp_path/"exports"))
    with TestClient(app, base_url="http://testserver/api/") as client:
        yield client


def test_preview_and_conflicting_edits(studio):
    state = studio.get("metacha/live").json()
    rev = state["revision"]
    assert studio.get("metacha/live", params={"since": rev}).json() == {"revision": rev}
    body = {"values": {"measure/Height": 2.5}}
    assert studio.post("metacha/one/edit", json=body).headers["content-type"] == "application/octet-stream"
    assert studio.get("metacha/live").json() == state
    url = "metacha/one/edit?revision=" + rev
    for invalid in ({"face/eye_l/x": .09}, {"face/nose/x": .01}, {"bad": 1}, {"measure/Height": 4},
                    {"face/eye_l/x": .01, "face/eye_r/x": .02}):
        assert studio.post(url, json={"values": invalid}).status_code == 422
        assert studio.get("metacha/live").json() == state
    response = studio.post(url, json=body)
    assert response.is_success
    assert studio.post(url, json={}).status_code == 409
    assert studio.get("metacha/live/mesh?revision="+rev).status_code == 409
    state = studio.get("metacha/live").json()
    assert state["values"] == body["values"] and state["measured"] == {"Height": 2.5}
    assert state["revision"] != rev
    assert studio.get("metacha/live/mesh?revision="+state["revision"]).content.endswith(response.content[-48:])
    waist = studio.get("metacha/one/controls").json()["controls"][1]
    assert waist["max"] == 1.5


def test_publish_reload_and_failed_candidate(studio, tmp_path):
    rev = studio.get("metacha/live").json()["revision"]
    data = {"values": {"measure/Height": 2.25}}
    state = studio.post("metacha/one/edit?summary=true&revision="+rev, json=data).json()
    url = "metacha/one/reload?revision=" + state["revision"]
    publish(tmp_path, "one", "partial")
    assert studio.post(url).status_code == 422
    assert studio.get("metacha/live").json() == state
    assert studio.get("metacha/one").json()["version"] == 1
    publish(tmp_path, "one", 2)
    updated = studio.post(url).json()
    assert updated["generation"] != state["generation"] and updated["values"] == data["values"]
    assert studio.get("metacha/one").json()["version"] == 2
    assert studio.post(url).status_code == 409
    publish(tmp_path, "two", 3)
    assert studio.get("metacha/live?scan=true").json()["available"] == ["one", "two"]
    added = studio.post("metacha/two/reload?revision="+updated["revision"]).json()
    assert added["profile"] == "one" and added["values"] == data["values"]
    assert studio.get("metacha/two").json()["version"] == 3
    export = studio.post("metacha/live/export?revision="+added["revision"]).json()
    assert Path(export["mesh"]).read_text().startswith("v 2.")
    assert json.loads(Path(export["parameters"]).read_text())["values"] == data["values"]
    switched = studio.post("metacha/two/edit?summary=true&revision="+added["revision"], json={}).json()
    restore = "metacha/live/restore"
    params = {"revision": switched["revision"], "snapshot": export["snapshot"]}
    assert studio.post(restore, params={**params, "snapshot": "../bad"}).status_code == 422
    restored = studio.post(restore, params=params).json()
    assert restored["profile"] == "one" and restored["values"] == data["values"]
    assert studio.post(restore, params=params).status_code == 409
    Path(export["parameters"]).write_text('{"profile":"two"}')
    assert studio.post(restore, params={**params, "revision": restored["revision"]}).status_code == 422
    assert studio.get("metacha/live").json() == restored


def test_reload_loses_race_to_newer_edit(studio, tmp_path, monkeypatch):
    state = studio.get("metacha/live").json()
    revision = state["revision"]
    publish(tmp_path, "one", 2)

    def during_load(model):
        response = studio.post("metacha/one/edit?revision="+revision, json={"values": {"measure/Height": 2.1}})
        assert response.is_success
        return {"version": model.version}

    with monkeypatch.context() as patch:
        patch.setattr(metacha, "describe", during_load)
        assert studio.post("metacha/one/reload?revision="+revision).status_code == 409
    assert studio.get("metacha/one").json()["version"] == 1
    assert studio.get("metacha/live").json()["values"] == {"measure/Height": 2.1}


def test_mcp_edits(studio, monkeypatch):
    pytest.importorskip("mcp")
    from openhuman.studio_app import mcp_server as bridge
    monkeypatch.setattr(bridge, "client", studio)
    state = bridge.studio_status()
    rev = state["revision"]
    assert bridge.studio_controls("eye")["total"] == 2
    assert bridge.studio_edit(rev, {"face/eye_l/x": .02}, preview=True)["preview"]
    assert bridge.studio_status() == state
    changed = bridge.studio_edit(rev, {"face/eye_l/x": .02, "measure/Height": 2.1})
    with pytest.raises(ValueError, match="409"):
        bridge.studio_edit(rev, reset=True)
    result = bridge.studio_edit(changed["revision"], {"measure/Height": None}, symmetric=False)
    assert result["values"] == {"face/eye_l/x": .02, "face/eye_r/x": -.02}
    with pytest.raises(ValueError, match="422"):
        bridge.studio_edit(result["revision"], {"unknown": 0})
    assert bridge.studio_status()["values"] == result["values"]
    with pytest.raises(ValueError):
        bridge.calibration_command(0, "open", {"discard": True})


def test_mcp_stdio():
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    async def check():
        server = mcp.StdioServerParameters(command=sys.executable, args=["-m", "openhuman.studio_app.mcp_server"])
        async with stdio_client(server) as pipes, mcp.ClientSession(*pipes) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert {t.name for t in tools if t.outputSchema} >= {"studio_status", "studio_edit", "calibration_state"}
            bad = await session.call_tool("studio_reload", {"profile": "../bad", "revision": "old"})
            assert bad.isError and "pattern" in bad.content[0].text

    asyncio.run(check())
