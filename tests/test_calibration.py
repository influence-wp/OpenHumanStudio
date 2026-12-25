import json

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageColor

from openhuman.calibration.checks import fingerprint, validate_plan
from metacha_creature_calibration.calibration.experience import nearest, remember
from openhuman.calibration.geometry import crossings
from openhuman.calibration.feedback import evaluate_cases
from metacha_creature_calibration.calibration.propose import generate, pick
from metacha_creature_calibration.calibration.views import BONE_LAYERS, VIEWS, render
from openhuman.calibration.workflow import require_review
from metacha_creature_calibration.calibration.workflow import prepare, review
from openhuman.core.specs import ArchetypeSpec
from openhuman.datasets.base import BodyDataset, BodySample, CustomFolderLoader
from openhuman.trainer import BodyTrainer, BodyTrainConfig


@pytest.fixture
def creature(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    arch = ArchetypeSpec("unknown", "creature", "Y", np.array(mesh.vertices, np.float32),
                         np.array(mesh.faces, np.int32))
    render(arch, tmp_path)
    _, _, p = pick(arch, tmp_path, ["front", 224, 224])
    assert p[2] == pytest.approx(1)
    with pytest.raises(ValueError, match="Background"):
        pick(arch, tmp_path, ["front", 0, 0])
    nodes = [
        dict(name="hub", points=[["front", 224, 224], ["back", 224, 224]]),
        dict(name="fin", parent="hub", points=[["front", 344, 224], ["back", 104, 224]]),
        dict(name="stalk", parent="hub", points=[["front", 224, 104], ["back", 224, 104]]),
    ]
    generate(arch, tmp_path, {"joints": nodes})
    assert arch.joint_plan.owners == {"fin": "hub", "stalk": "hub"}
    np.testing.assert_allclose(arch.default_skin_weights.sum(1), 1, atol=1e-6)
    samples = []
    for i in range(6):
        scale = np.array([1 + .03*i, 1 + .02*(i%3), 1-.02*i], np.float32)
        samples.append(BodySample(str(i), arch.vertices*scale,
                                  arch.skeleton.rest_local_translations*scale))
    ds = BodyDataset(arch, samples)
    CustomFolderLoader.save_body(ds, tmp_path / "data")
    return CustomFolderLoader.load_body(tmp_path / "data")


def test_separate_bone_views(creature, tmp_path):
    arch = creature.archetype
    arch.skeleton.core_joint_indices = [0]
    arch.skeleton.dependent_joint_indices = [1]
    arch.skeleton.surface_joint_vertex_map = {2: 0}
    render(arch, tmp_path)
    for view in VIEWS:
        for key in BONE_LAYERS:
            with Image.open(tmp_path / f"{view}_{key}.png") as image:
                colors = set(image.getdata())
            for role, (_, color) in BONE_LAYERS.items():
                assert (ImageColor.getrgb(color) in colors) == (role == key)


def test_visual_candidate_training_and_feedback(creature, tmp_path):
    out = tmp_path / "audit"
    trainer = BodyTrainer(BodyTrainConfig(device="cpu", train_skin_pca=False, train_rbf_pca=False,
                                         min_global_modes=1, max_global_modes=3))
    with pytest.raises(ValueError, match="reviewed"):
        trainer.train(creature)
    report = prepare(creature, out)
    assert report["status"] == "REVIEW"
    review(out, "REVIEW", "uncertain joint")
    with pytest.raises(ValueError, match="review"):
        trainer.train(creature, calibration=out)
    review(out, "PASS", "fixture landmarks confirmed")
    model, metrics = trainer.train(creature, calibration=out)
    assert metrics.regional_joint_mode_counts["hub"] > 0
    assert model.archetype.joint_plan.owners["fin"] == "hub"
    result = evaluate_cases(model, [{}])
    assert result["results"][0]["new_pairs"] == []
    (out / "feedback.json").write_text(json.dumps(result))
    library = tmp_path / "library"
    key = remember(library, creature, out, "fin")
    assert nearest(library, creature.archetype)[0][:3] == (0, key, "fin")
    case = json.loads((library / (key + ".json")).read_text())
    assert case["feedback"]["topology"] == result["topology"]
    assert "待复核" not in (out / "report.html").read_text(encoding="utf-8")
    snapshot = out / "archetype" / "archetype_meta.json"
    old = snapshot.read_bytes()
    snapshot.write_bytes(old + b" ")
    with pytest.raises(ValueError, match="stale"):
        require_review(creature, out)
    snapshot.write_bytes(old)
    prev = creature.samples[0].neutral_vertices.copy()
    creature.samples[0].neutral_vertices[0, 0] += .1
    with pytest.raises(ValueError, match="stale"):
        require_review(creature, out)
    creature.samples[0].neutral_vertices = prev
    report["geometry"]["uncovered"] += 1
    (out / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="stale"):
        require_review(creature, out)


def test_invalid_joint_and_mask(creature, tmp_path):
    a = creature.archetype
    a.skeleton.dependent_joint_indices = [1]
    with pytest.raises(ValueError, match="partition"):
        validate_plan(a)
    a.skeleton.dependent_joint_indices = []
    a.joint_plan.owners["fin"] = "missing"
    with pytest.raises(ValueError, match="region"):
        validate_plan(a)
    a.joint_plan.owners["fin"] = "hub"
    for r in a.regions:
        r.weights[r.vertex_indices == 0] = 0
    assert prepare(creature, tmp_path)["status"] == "FAIL"
    with pytest.raises(ValueError):
        review(tmp_path, "PASS", "invalid")


def test_crossing_and_cache_identity():
    f = np.array([[0, 1, 2], [3, 4, 5]])
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [.4, .5, 1], [.5, .5, -1], [.6, .7, 1]])
    assert len(crossings(v, f)) == 1
    key = fingerprint(v, f)
    v[3:, 2] += 2
    assert not crossings(v, f)
    assert key != fingerprint(v, f)


def test_paired_handoff_and_mismatched_manifest(creature, tmp_path):
    from copy import deepcopy
    from openhuman.calibration import component
    from openhuman.calibration.workflow import require_pair
    from openhuman.datasets.base import FaceDataset, FaceSample
    from scripts.train_metacha import load_pair, validate_pair

    # Producer receives an external registered dataset and emits only files.
    src = tmp_path / "registered"
    head = deepcopy(creature.archetype)
    head.domain = "face"
    head.body_vertex_indices = np.arange(head.num_vertices, dtype=np.int32)
    head.attachment_weights = np.ones(head.num_vertices, dtype=np.float32)
    samples = [FaceSample(s.sample_id, s.neutral_vertices, s.world_joints) for s in creature.samples]
    CustomFolderLoader.save_body(creature, src / "body")
    CustomFolderLoader.save_face(FaceDataset(head, samples), src / "face")
    metadata = {"source": "fixture"}
    (src / "registration.json").write_text(json.dumps(metadata))

    root = tmp_path / "out"
    paired = component("calibration.paired")
    paired.prepare_pair(root, "custom", None, src)
    with pytest.raises(FileExistsError):
        paired.prepare_pair(root, "custom", None, src)
    reports = root / "calibration"
    body, face = load_pair(root / "dataset")
    for part in ("body", "face"):
        review(reports / part, "PASS", "Synthetic paired fixture")
    require_pair(body, face, reports, metadata)
    with pytest.raises(ValueError, match="bundle"):
        require_pair(body, face, reports, {"source": "changed"})

    manifest = reports / "pair.json"
    manifest.unlink()
    with pytest.raises(ValueError, match="bundle"):
        require_pair(body, face, reports, metadata)
    for check in (paired.validate_pair, validate_pair):
        face.samples.reverse()
        with pytest.raises(ValueError, match="identities"):
            check(body, face)
        face.samples.reverse()
        face.samples[0].neutral_vertices[0, 1] += .02
        with pytest.raises(ValueError, match="Unregistered"):
            check(body, face)
        face.samples[0].neutral_vertices[0, 1] -= .02

    for check in (paired.validate_pair, validate_pair):
        body.archetype.skeleton.surface_joint_vertex_map = {1: 0}
        face.archetype.skeleton.surface_joint_vertex_map = {1: 1}
        with pytest.raises(ValueError, match="surface anchor"):
            check(body, face)
        face.archetype.skeleton.surface_joint_vertex_map = {1: 0}
        check(body, face)
