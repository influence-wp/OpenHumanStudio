import json
import numpy as np
import pytest
import trimesh

from openhuman.calibration.checks import region_weights
from metacha_creature_calibration.calibration.editor import CalibrationEditor
from openhuman.core.specs import ArchetypeSpec, PatchSpec
from openhuman.studio_app.calibration import calibration_routes


def template():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    v = np.array(sphere.vertices, np.float32)
    return ArchetypeSpec("creature", "creature", "Y", v, np.asarray(sphere.faces, np.int32),
                         regions=[PatchSpec("base", np.arange(len(v)), np.ones(len(v), np.float32))])


def test_visible_weight_edit_and_version(tmp_path):
    src = template()
    editor = CalibrationEditor(src)
    editor.execute(dict(op="create", name="fin"))
    editor.execute(dict(op="polygon", region="fin", points=[[145,145],[310,145],[310,310],[145,310]]))
    painted = region_weights(editor.arch)
    assert not painted[src.vertices[:, 2] < 0, 1].any()
    assert painted[:, 1].max() == 1
    editor.execute(dict(op="erase", region="fin", points=[[224,224]], radius=42, strength=.5))
    np.testing.assert_allclose(region_weights(editor.arch).sum(1), 1)
    assert np.any(region_weights(editor.arch)[:, 1] == .5)
    editor.execute(dict(op="undo"))
    np.testing.assert_array_equal(region_weights(editor.arch), painted)
    editor.execute(dict(op="redo"))
    editor.execute(dict(op="smooth", region="fin"))
    editor.execute(dict(op="rename", region="fin", name="tip"))
    editor.execute(dict(op="landmark", view="back", name="anchor", points=[[224,224]]))
    dest = editor.save(tmp_path)
    assert editor.validate()["uncovered"] == 0
    saved = ArchetypeSpec.load(dest)
    assert src.vertices[saved.landmarks["anchor"], 2] < 0
    assert len(src.regions) == 1 and not src.landmarks
    assert saved.regions[-1].name == "tip"
    np.testing.assert_allclose(region_weights(saved),region_weights(editor.arch))
    assert editor.save(tmp_path) != dest


def test_mirror_and_atomic_error():
    editor = CalibrationEditor(template())
    for name in ("left","right"):
        editor.execute(dict(op="create", name=name))
    editor.execute(dict(op="brush", region="left", points=[[350,224]], radius=36))
    editor.execute(dict(op="mirror", region="left", target="right"))
    xyz = editor.arch.vertices
    weights = region_weights(editor.arch)
    assert np.all(xyz[weights[:, 2]>0,0] < 0)
    assert weights[:, 1].sum() == weights[:, 2].sum() > 0
    editor.execute(dict(op="delete", region="left"))
    last = editor.arch
    with pytest.raises(ValueError):
        editor.execute(dict(op="brush", region="right", points=[[1,1]], radius=1))
    assert editor.arch is last


def test_shared_api(tmp_path):
    from fastapi import HTTPException
    template().save(tmp_path/"outputs"/"sample")
    routes = {r.path.split("/")[-1]: r.endpoint for r in calibration_routes(tmp_path).routes}
    state = routes["state"]()
    cmd = dict(op="create", name="fin", revision=state["revision"])
    updated = routes["command"](cmd)
    assert not updated["saved"]
    with pytest.raises(HTTPException) as e:
        routes["command"](cmd)
    assert e.value.status_code == 409
    undo = routes["command"](dict(op="undo", revision=updated["revision"]))
    assert undo["saved"]
    saved = routes["command"](dict(op="save", revision=undo["revision"]))
    assert saved["asset"] != state["asset"]
    path = tmp_path/"outputs"/saved["asset"]/"archetype_meta.json"
    assert json.loads(path.read_text())["name"] == "creature"
