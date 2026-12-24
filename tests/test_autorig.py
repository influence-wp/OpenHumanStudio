from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from metacha_creature_calibration.calibration.autorig import bind
from openhuman.calibration.checks import rest_positions
from metacha_creature_calibration.calibration.rig_audit import audit
from metacha_creature_calibration.calibration.workflow import prepare, review
from openhuman.core.specs import ArchetypeSpec
from openhuman.datasets.base import BodyDataset, BodySample
from openhuman.trainer import BodyTrainer, BodyTrainConfig


def chain():
    mesh = trimesh.creation.uv_sphere(count=[32, 12])
    mesh.vertices[:, 2] *= 7
    arch = ArchetypeSpec("tail", "creature", "Z", np.array(mesh.vertices, np.float32),
                         np.array(mesh.faces, np.int32))
    assert bind(arch) == "chain"
    return arch


def test_bind_pose_and_shape(tmp_path):
    arch = chain()
    arch.save(tmp_path / "rig")
    arch = ArchetypeSpec.load(tmp_path / "rig")
    s = arch.skeleton
    assert len(s.core_joint_indices) == 6 and len(s.dependent_joint_indices) == 4
    joints = rest_positions(s)
    scales = np.array([[1+.01*i, 1-.03*i, 1+.04*i] for i in range(6)], np.float32)
    samples = [BodySample(str(i), arch.vertices*k, joints*k) for i, k in enumerate(scales)]
    ds = BodyDataset(arch, samples)
    report = prepare(ds, tmp_path / "review")
    assert report["geometry"]["rig"]["status"] == "REVIEW"
    review(tmp_path / "review", "PASS", "Synthetic chain test fixture")
    model, metrics = BodyTrainer(BodyTrainConfig(device="cpu", train_skin_pca=False,
                                                min_global_modes=1, max_global_modes=3)).train(
        ds, calibration=tmp_path / "review")
    assert metrics.regional_joint_mode_counts["segment_0"] == 1
    basis = model.joint_pca_matrix.reshape(s.num_joints, 3, -1)
    assert s.parent_indices[6] == 1
    torch.testing.assert_close(.18*basis[2], basis[6])
    assert basis[6].abs().max() > 0
    pose = torch.zeros(s.num_joints, 3)
    pose[1, 0] = np.pi/3
    v, world, _, rest = model.evaluate_posed_torch(torch.zeros(model.num_global_modes),
                                                   pose_rotations_xyz=pose)
    assert torch.isfinite(v).all() and not torch.allclose(v, rest)
    assert arch.rig_schema is None and not arch.joint_plan.correctives
    assert model.rbf_pca is None
    rig = model.build_character_rig(model.create_state())
    assert rig.skeleton.dependent_joint_indices == s.dependent_joint_indices
    torch.testing.assert_close(rig.skin_weights, torch.from_numpy(arch.default_skin_weights))
    torch.testing.assert_close(world[6, :3, :3], world[1, :3, :3])
    assert world[6, 2, 1].item() == pytest.approx(np.sin(np.pi/3), abs=1e-5)


def test_reject_broken_rig():
    arch = chain()
    with pytest.raises(ValueError, match="existing"):
        bind(arch)
    assert (arch.default_skin_weights[:, 6:].max(0) > .01).all()
    arch.default_skin_weights[:, 6] = 0
    arch.default_skin_weights /= arch.default_skin_weights.sum(1, keepdims=True)
    assert audit(arch)["status"] == "FAIL"
    arch.default_skin_weights[0] = 0
    with pytest.raises(ValueError, match="influences"):
        audit(arch)


def test_reference_binding_and_pose_inputs(tmp_path):
    from metacha_creature_calibration.calibration.pose_sweep import samples

    root = Path(__file__).resolve().parents[1]
    target = root / "outputs/industrial_v2/calibration/archetype"
    ref = next((root/"benchmarks/humanoit_home").rglob("form-v1.bin"), None)
    if ref is None or not (target/"archetype_geo.npz").exists():
        pytest.skip("Requires the local reference and registered target mesh")
    source = ArchetypeSpec.load(target)
    arch = ArchetypeSpec("unbound", "creature", source.up_axis, source.vertices, source.faces)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    assert bind(arch, reference=ref) == "metahuman"
    again = ArchetypeSpec("unbound", "creature", source.up_axis, source.vertices, source.faces)
    bind(again, reference=ref)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    np.testing.assert_array_equal(arch.default_skin_weights, again.default_skin_weights)
    np.testing.assert_array_equal(arch.skeleton.rest_local_translations, again.skeleton.rest_local_translations)
    arch.save(tmp_path)
    arch = ArchetypeSpec.load(tmp_path)
    s = arch.skeleton
    helpers = s.dependent_joint_indices + list(s.surface_joint_vertex_map)
    assert len(s.core_joint_indices) == 26
    assert len(s.dependent_joint_indices) == 18 and len(s.surface_joint_vertex_map) == 60
    assert all(s.joint_names[j].startswith("bd_") for j in helpers)
    for side in ("l", "r"):
        assert s.parent_indices[s.joint_index("bd_clavicle_pec_"+side)] == s.joint_index("spine_05")
        anchors = [s.surface_joint_vertex_map[s.joint_index("bd_breast_"+part+"_"+side)]
                   for part in ("body", "outer", "lower", "inner")]
        assert len(set(anchors)) == 4
    assert arch.rig_schema is None and not arch.joint_plan.correctives
    w = arch.default_skin_weights
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
    assert w.min() >= 0 and (w > 0).sum(1).max() <= 8 and (w[:, helpers].max(0) > 0).all()
    x, y, z = arch.vertices.T
    lips = (np.abs(x) < .03) & (np.abs(y-1.557) < .003) & (z > .125)
    assert lips.any() and np.all(w[lips, s.joint_index("head")] == 1.)
    poses = list(samples(arch))
    assert len(poses) == 219
    assert all(not delta[helpers].any() for _, _, _, delta in poses)
    assert not poses[-1][-1].any()
