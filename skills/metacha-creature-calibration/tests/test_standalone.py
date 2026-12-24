"""Exercise only the packaged CLI, public data format and standalone editor."""
import json
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from metacha_creature_calibration.calibration.__main__ import main
from metacha_creature_calibration.calibration.checks import rest_positions
from metacha_creature_calibration.calibration.experience import nearest, remember
from metacha_creature_calibration.calibration.workflow import require_review
from metacha_creature_calibration.core.specs import ArchetypeSpec
from metacha_creature_calibration.datasets.base import BodyDataset, BodySample, CustomFolderLoader
from metacha_creature_calibration.studio_app.calibration import create_app


def test_mesh_to_review(tmp_path, monkeypatch):
    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["metacha-creature-calibration", *map(str, args)])
        main()

    obj = tmp_path / "chain.obj"
    mesh = trimesh.creation.uv_sphere(count=[32, 12])
    mesh.vertices[:, 2] *= 7
    mesh.export(obj)
    rig = tmp_path / "outputs" / "rig"
    cli("autorig", obj, rig, "--up", "Z")
    audit = json.loads((rig / "rig.json").read_text())
    assert audit["profile"] == "chain" and audit["status"] == "REVIEW"
    assert audit["pose_count"] > 0 and audit["failed_poses"] == 0
    assert len(audit["helpers"]) == 4
    assert all(name.startswith("bd_") and row["peak"] > 0 for name, row in audit["helpers"].items())
    arch = ArchetypeSpec.load(rig / "archetype")
    np.testing.assert_allclose(arch.default_skin_weights.sum(1), 1, atol=1e-6)
    assert not arch.joint_plan.correctives and arch.rig_schema is None
    for role in ("core", "dependent", "surface"):
        assert (rig / "views" / f"front_{role}.png").is_file()

    xyz = rest_positions(arch.skeleton)
    samples = [BodySample(str(i), arch.vertices * s, xyz * s) for i, s in enumerate((1., 1.1, .9))]
    data, out = tmp_path / "samples", tmp_path / "calibration"
    CustomFolderLoader.save_body(BodyDataset(arch, samples), data)
    ds = CustomFolderLoader.load_body(data)
    cli("prepare", data, out)
    with pytest.raises(ValueError, match="findings"):
        cli("review", out, " ", "PASS")
    cli("review", out, "Synthetic fixture", "PASS")
    require_review(ds, out)
    library = tmp_path / "cases"
    key = remember(library, ds, out, "Four weighted helpers")
    assert nearest(library, arch)[0][:2] == (0, key)
    ds.samples[0].neutral_vertices[0, 0] += .01
    with pytest.raises(ValueError, match="stale"):
        require_review(ds, out)


def test_standalone_studio(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        page = client.get("/")
        assert page.status_code == 200 and "__THREE__" not in page.text
        for file in ("calibration.css", "calibration.js", "calibration-view.js"):
            assert client.get("/api/calibration/ui/" + file).status_code == 200
        assert client.get("/api/calibration/ui/unknown.js").status_code == 404
        assert client.get("/api/calibration/lib/build/three.module.js").status_code == 404
        assert client.get("/api/calibration/assets").json() == {"assets": [], "template": False}
        assert client.get("/api/calibration/state").status_code == 404
