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


def test_head_chain_preserves_weighted_descendants_only():
    from metacha_creature_calibration.calibration.anny_head import face_chain

    names = ["root", "head", "eye.L", "eye.R", "jaw", "hinge", "tongue01", "tongue02", "arm"]
    parents = [-1, 0, 1, 1, 1, 4, 5, 6, 0]
    weights = np.zeros((2, len(names)))
    weights[0, [6, 7]] = [.3, .7]
    weights[1, 8] = 1.
    order, labels, chain = face_chain(names, parents, weights)
    assert order == [1, 2, 3, 4, 6, 7]
    assert labels == ["head", "eye.L", "eye.R", "jaw", "bd_tongue01", "bd_tongue02"]
    assert chain == [-1, 0, 0, 0, 3, 4]
    for index, bad in ((4, 0), (5, 5), (5, 6)):
        malformed = parents.copy()
        malformed[index] = bad
        with pytest.raises(ValueError, match="Invalid head hierarchy"):
            face_chain(names, malformed, weights)


def test_mirrored_crossing_with_both_endpoints_on_edges():
    from metacha_creature_calibration.calibration.geometry import crossings

    a = np.array([[-1., 0., -1.], [1., 0., 1.], [1., 2., 1.]])
    b = a * [-1., 1., 1.]
    faces = np.arange(6).reshape(2, 3)
    # The two plane sections coincide along y in [0, 1]. A single point is contact.
    assert len(crossings(np.vstack((a, b)), faces)) == 1
    assert not crossings(np.vstack((a, b + [0., 1., 0.])), faces)
    assert not crossings(np.vstack((a, a)), faces)


def test_anny_anatomical_limits_and_joint_ownership(monkeypatch):
    from types import SimpleNamespace
    from metacha_creature_calibration.calibration import profiles

    names = "root head neck01 neck02 neck03 spine01 spine02 spine03 spine04 spine05".split()
    paired = ("eye pelvis clavicle shoulder01 upperarm01 upperarm02 lowerarm01 lowerarm02 wrist "
              "finger1-1 upperleg01 upperleg02 lowerleg01 lowerleg02 foot toe1-1").split()
    names.extend(f"{name}.{side}" for side in "LR" for name in paired)
    points = np.random.default_rng(11).uniform(-.5, .5, (len(names), 3))
    monkeypatch.setattr(profiles, "rest_positions", lambda sk: points)
    fields, plan = profiles._anny(SimpleNamespace(joint_names=names), points, np.eye(len(names)))
    np.testing.assert_allclose(sum(fields.values()), 1., atol=1e-7)
    limits = profiles.anny_body_pca(SimpleNamespace(regions=profiles._regions(fields)))
    assert limits["global_modes"] == 15
    assert len(limits["shape_limits"]) == 27 and sum(limits["shape_limits"].values()) == 379
    assert len(plan.limits) == 16 and sum(plan.limits.values()) == 50
    for side in "LR":
        for joint, region in (("lowerarm01", "upperarm"), ("wrist", "forearm"),
                              ("lowerleg01", "thigh"), ("foot", "calf")):
            owner = plan.owners[f"{joint}.{side}"]
            assert owner == f"{region}_{side.lower()}" and plan.limits[owner] == 1
        for region in ("elbow", "wrist", "knee"):
            name = f"{region}_{side.lower()}"
            assert limits["shape_limits"][name] == 15 and name not in plan.limits


def test_measurement_views_use_solver_interpolation_and_axis():
    from types import SimpleNamespace
    from metacha_creature_calibration.calibration.views import measurement_paths
    from metacha_creature_calibration.core.specs import MeasurementContourSpec

    v = np.array([[0., 0., 0.], [4., 1., 0.], [2., 2., 0.]])
    ring = MeasurementContourSpec("ring", "circumference", edge_samples=[(0, 1, .75), (1, 2, .5), (2, 0, .25)])
    height = MeasurementContourSpec("height", "axis", vertex_indices=[0, 2], axis=1)
    arch = SimpleNamespace(vertices=v, measurements=[ring, height])
    (_, loop), (_, line) = measurement_paths(arch, lambda x: x)
    np.testing.assert_allclose(loop, [[1., .25], [3., 1.5], [.5, .5], [1., .25]])
    np.testing.assert_allclose(line, [[2., 0.], [2., 2.]])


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


def test_local_support_preserves_parent_influence_and_correspondence(monkeypatch):
    from metacha_creature_calibration.calibration import smal_face
    from metacha_creature_calibration.calibration.paired import validate_pair
    from metacha_creature_calibration.core.specs import JointPlan, SkeletonSpec
    from metacha_creature_calibration.datasets.base import FaceDataset, FaceSample

    # Two nearby but disconnected triangles represent opposite lip surfaces.
    v = np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32) * .01
    v = np.vstack([v, v + np.array([0, 0, .001], np.float32)])
    f = np.arange(6, dtype=np.int32).reshape(2, 3)
    t = np.zeros((2, 3), np.float32)
    w = np.repeat(np.array([[.6, .4]], np.float32), 6, axis=0)
    ids = np.array([3, 4, 5, 0, 1, 2])
    a = ArchetypeSpec("body", "body", "Y", v[ids], ids[f],
                      skeleton=SkeletonSpec(["head", "jaw"], [-1, 0], t, t, [0, 1]), default_skin_weights=w.copy(),
                      joint_plan=JointPlan())
    h = ArchetypeSpec("head", "face", "Y", v, f, skeleton=SkeletonSpec(["head", "jaw"], [-1, 0], t, t, [0, 1]),
                      default_skin_weights=w.copy(), body_vertex_indices=ids, attachment_weights=np.ones(6),
                      symmetry_vertex_map=np.array([1, 0, 2, 4, 3, 5]))
    body = BodyDataset(a, [BodySample("test", a.vertices, t)])
    face = FaceDataset(h, [FaceSample("test", v, t)])
    holdout = BodySample("extra", a.vertices * 2, t)
    monkeypatch.setattr(smal_face, "_supports", lambda _: [
        ("bd_upper_lip", "head", 2, .04), ("bd_lower_lip", "jaw", 5, .04)])
    smal_face.add_face_support(body, face, [holdout])
    validate_pair(body, face)
    assert a.skeleton.surface_joint_vertex_map == {2: 5, 3: 2}
    np.testing.assert_array_equal(holdout.world_joints[2:], holdout.neutral_vertices[[5, 2]])
    skin = h.default_skin_weights
    assert np.all(skin[:3, 2] > 0) and np.all(skin[3:, 3] > 0)
    assert not skin[:3, 3].any() and not skin[3:, 2].any()
    np.testing.assert_allclose(skin[:, :2] + skin[:, 2:], w)
    np.testing.assert_array_equal(a.default_skin_weights[ids], skin)
    np.testing.assert_array_equal(h.identity_weights[:, :2], w)


def test_face_markers_mirror_review_and_undo():
    from metacha_creature_calibration.core.specs import PatchSpec
    from metacha_creature_calibration.calibration.editor import CalibrationEditor
    from metacha_creature_calibration.calibration.face_landmarks import check_markers, mark_head

    v = np.array([[x, y, 0] for y in (0., 1.) for x in (-1., 0., 1.)], np.float32)
    f = np.array([[0, 1, 3], [3, 1, 4], [1, 2, 4], [4, 2, 5]], np.int32)
    patch = PatchSpec("snout", np.arange(6), np.ones(6))
    a = ArchetypeSpec("custom", "face", "Y", v, f, regions=[patch], attachment_weights=np.ones(6),
                      symmetry_vertex_map=np.array([2, 1, 0, 5, 4, 3]))
    mark_head(a)
    assert not a.landmarks  # no template transfer onto an unrelated topology
    left, right = "detail.snout.a", "detail.snout.b"
    a.landmarks.update({left: 2, right: 0, "handle.snout": 1, "palate": 1})
    assert check_markers(a)["detail"] == {left: 2, right: 0}
    editor = CalibrationEditor(a)
    q, _ = editor.visible("front")
    editor.execute(dict(op="landmark", name=left, points=[q[5, :2]-[2, -2]]))
    assert editor.arch.landmarks[left] == 5 and editor.arch.landmarks[right] == 3
    assert editor.arch.landmarks["palate"] == 1 and a.landmarks[left] == 2
    editor.execute(dict(op="undo"))
    assert editor.arch.landmarks == a.landmarks
    editor.execute(dict(op="rename", region="snout", name="crest"))
    assert check_markers(editor.arch)["handle"] == {"handle.crest": 1}
    a.landmarks["detail.snout.extra"] = 2
    with pytest.raises(ValueError, match="Duplicate"):
        check_markers(a)
    del a.landmarks["detail.snout.extra"], a.landmarks[right]
    with pytest.raises(ValueError, match="mirrored"):
        check_markers(a)
    a.attachment_weights[2] = 0
    with pytest.raises(ValueError, match="outside"):
        check_markers(a)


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
