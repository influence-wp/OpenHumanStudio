"""Calibrated head fields and closed-shell binding without private assets."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from openhuman.calibration.joint_distance import shells, _CPU
from openhuman.core.joint_estimator import JointEstimator, local_coordinates
from openhuman.rigger.landmark_field import LandmarkField
from openhuman.rigger.neutral import NeutralEditor
from openhuman.trainer.mode_selection import energy_rank, joint_peaks, visible_axes


def test_energy_and_visibility_are_separate_filters():
    energy = np.array([90., 8., 1., 1.])
    assert energy_rank(energy, .98) == 2
    assert energy_rank(energy, .99) == 3
    assert energy_rank(energy, 1.) == 4
    assert energy_rank(np.zeros(5), .98) == 0
    regions = [SimpleNamespace(name=a, symmetric_partner=b) for a, b in [("a", "b"), ("b", "a")]]
    report = {}
    selected = visible_axes(regions, dict(a=energy, b=energy),
                            dict(a=np.array([.01, .002, .001]), b=np.array([.01, .0008, .001])),
                            .001, report)
    for key in ("a", "b"):
        np.testing.assert_array_equal(selected[key], [0, 2])
        assert report[key]["retained"] == pytest.approx(.91)
        assert report[key]["peak_mm"] == [10., 1.]


def test_reviewed_limits_are_local_to_the_target_and_preserve_pairs():
    from scripts.train_metacha import calibrated_config, training_config

    cfg, _ = training_config()
    regions = [SimpleNamespace(name=a, symmetric_partner=b) for a, b in [("a", "b"), ("b", "a")]]
    arch = SimpleNamespace(regions=regions)
    meta = dict(global_modes=15, shape_limits={"a": 11, "b": 11})
    tuned = calibrated_config(cfg, arch, {"body_pca": meta})
    assert tuned.max_global_modes == 15 and tuned.regional_variance_ratio == 1.
    assert tuned.regional_mode_limits == meta["shape_limits"]
    assert calibrated_config(cfg, arch, {}) is cfg and cfg.regional_mode_limits is None
    for bad in ({}, dict(meta, global_modes=False), dict(meta, shape_limits={"a": 11}),
                dict(meta, shape_limits={"a": 11, "b": 2}), dict(meta, shape_limits={"a": 0, "b": 0})):
        with pytest.raises(ValueError, match="PCA"):
            calibrated_config(cfg, arch, dict(body_pca=bad))
    spectrum = {r.name: np.array([4., 1., 0.]) for r in regions}
    peaks = {r.name: np.array([.002, .001, 0.]) for r in regions}
    report = {}
    selected = visible_axes(regions, spectrum, peaks, {"a": .0005, "b": .0015}, report)
    assert report["b"]["min_peak_mm"] == pytest.approx(1.5)
    for key in selected:
        np.testing.assert_array_equal(selected[key], [0])


def test_compact_global_projection_keeps_local_detail_and_floor_invariance():
    import torch
    from openhuman.trainer.paired import project_body

    basis = np.zeros((6, 2), dtype=np.float32)
    basis[0, 0] = basis[5, 1] = .1
    model = SimpleNamespace(archetype=SimpleNamespace(skeleton=None, up_axis="Y"),
                            num_global_modes=1, num_raw_controls=2, num_raw_joint_controls=0,
                            mean_vertices=torch.zeros((2, 3)), identity_vertex_eval_matrix=basis,
                            gui_to_raw_full=np.array([[1, 1, 0], [0, 0, 1]], np.float32), sym_to_gui_matrix=np.eye(3))
    model.symmetric_vertex_eval_matrix = basis @ model.gui_to_raw_full
    head = SimpleNamespace(body_vertex_indices=np.array([1]), attachment_weights=np.zeros(1))
    vertices = np.array([[[.1, 0., 0.], [0., 0., .2]], [[.1, 2., 0.], [0., 2., .2]]])
    global_only = project_body(model, head, vertices, None, False)
    full = project_body(model, head, vertices, None, True)
    np.testing.assert_allclose(global_only[:, 1:], 0.)
    np.testing.assert_allclose(full[0], full[1])
    assert full.shape == (2, 3) and full[0, 2] == pytest.approx(2., abs=.02)
    state = SimpleNamespace(gui=np.array([0., 0., .25], np.float32))
    model.state_to_gui_vector = lambda st: st.gui.copy()
    model.gui_vector_to_state = lambda st, new: setattr(st, "gui", new)
    editor = SimpleNamespace(body=model)
    NeutralEditor._add_local(editor, state, {"local_coeffs": full[0, 1:]})
    assert state.gui[2] == pytest.approx(full[0, 2]+.25)


def test_sampling_preserves_slashes_in_measurement_names():
    from scripts.validate_metacha_edits import sampled_pairs

    key = "measure/Masculine/Feminine"
    editor = SimpleNamespace(
        limits={"mean": {key: (0., 1.), "shape/chest/0": (-3., 3.)}},
        specs={key[8:]: SimpleNamespace(category="Global")}, size="Height",
        center=lambda preset, name: 0., secondary=lambda name: False,
    )
    rows = list(sampled_pairs(editor, [.5], seed=42))
    assert rows and all(set(values) == set(editor.limits["mean"]) for _, _, values, _ in rows)


def test_joint_visibility_uses_the_skinned_surface():
    # The first translation moves a child. The second moves an unweighted joint.
    offsets = np.zeros((4, 3, 2))
    offsets[1, 0, 0], offsets[3, 0, 1] = .002, .01
    skin = np.array([[.5, 0., .5, 0.], [1., 0., 0., 0.]])
    rotations = np.tile(np.eye(3), (4, 1, 1))
    np.testing.assert_allclose(joint_peaks(offsets, rotations, [-1, 0, 1, 0], skin), [.001, 0.])


def test_mirrored_landmark_gain_falloff_and_cut():
    head = SimpleNamespace(
        vertices=np.array([[.006, 0, 0], [-.006, 0, 0], [0, .08, 0], [.01, .002, 0], [0, -.3, 0]]),
        regions=[SimpleNamespace(name="nose")],
        landmarks={"handle.nose": 2, "detail.nose.a": 0, "detail.nose.b": 1,
                   "detail.nose.tip": 2, "jaw_pivot": 4},
        attachment_weights=np.array([.8, .8, 1., 1., 0.]),
        symmetry_vertex_map=np.array([1, 0, 2, 3, 4]), num_vertices=5)
    layer = LandmarkField(head)
    assert layer.handles == {"nose": 2} and layer.peers["nose.a"] == "nose.b"
    shift = np.array([.002, .001, -.001])
    delta = layer.displace({"nose.a": shift}, True) * head.attachment_weights[:, None]
    np.testing.assert_allclose(delta[0], shift, atol=1.e-8)
    np.testing.assert_allclose(delta[1], shift * [-1, 1, 1], atol=1.e-8)
    np.testing.assert_array_equal(delta[4], np.zeros(3))
    assert 0 < delta[3, 1] < .002
    assert layer.displace({"nose.tip": shift}, True)[2, 0] == 0
    np.testing.assert_allclose(layer.displace({"nose.tip": shift}, False)[2], shift)
    a = layer.displace({"nose.tip": shift, "nose.a": shift}, True)
    b = layer.displace({"nose.a": shift, "nose.tip": shift}, True)
    np.testing.assert_allclose(a, b, atol=1e-8)
    head.landmarks["detail.nose.invalid"] = 4
    with pytest.raises(ValueError, match="Invalid calibrated"):
        LandmarkField(head)


def test_sparse_landmark_spreads_motion_without_extending_travel():
    xy = np.indices((11, 11)).reshape(2, -1).T
    vertices = np.column_stack((xy*.01, np.zeros(len(xy))))
    v = np.vstack((vertices, [0., 0., -.2]))
    head = SimpleNamespace(vertices=v, num_vertices=len(v), regions=[SimpleNamespace(name="cap")],
                           landmarks={"detail.cap.top": 60}, symmetry_vertex_map=None,
                           attachment_weights=np.ones(len(v)))
    field = LandmarkField(head)
    w = field.fields["cap.top"]
    assert field.limits["cap.top"] == pytest.approx(.22*.24*.2)
    assert w[60] == 1 and w[-1] == 0
    assert np.count_nonzero(w > .5) >= 19


def test_head_contact_refit_uses_only_retained_parameters():
    from openhuman.calibration.geometry import crossings
    from openhuman.trainer.paired import _refit_contacts

    v = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.],
                  [0., 0., -.1], [.3, 0., .3], [0., .4, .3]])
    f = np.arange(6).reshape(2, 3)
    arch = SimpleNamespace(faces=f, default_skin_weights=np.ones((6, 1)),
                           skeleton=SimpleNamespace(joint_names=["head"]))
    parts = [SimpleNamespace(packed_indices=ids, blend_weights=np.ones(3),
                            pca_modes=np.empty((9, 0))) for ids in f]
    state = SimpleNamespace(translations=[np.zeros(3), np.zeros(3)], pca_weights=[np.empty(0), np.empty(0)])
    pm = SimpleNamespace(archetype=arch, patches=parts, num_joints=0,
                         evaluate_state=lambda s: (None, v + np.repeat(s.translations, 3, axis=0)))
    target = v.copy()
    target[3:, 2] += .2
    assert crossings(v, f)
    assert _refit_contacts(pm, state, np.ones(6), target, None) == 6
    assert not crossings(pm.evaluate_state(state)[1], f)
    assert all(w.size == 0 for w in state.pca_weights)
    assert _refit_contacts(pm, state, np.ones(6), target, None) == 0


def test_bind_weights_round_trip_and_joint_checks(tmp_path):
    points = np.array([[0., 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    v = np.stack([points, points*2, points+.4])
    w = local_coordinates(v, v.mean(1), np.arange(4))
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.)
    estimator = JointEstimator(w[:, None], np.eye(1), [0], [], [])
    path = tmp_path/"estimator.json"
    estimator.save(path)
    loaded = JointEstimator.load(path)
    np.testing.assert_allclose(loaded.estimate_world_positions(points)[0], points.mean(0), atol=1e-6)
    q = dict(reversed=0, crossings=0, min_cos=1., min_stretch=1., max_stretch=1.,
             max_error_mm=0., semantic_error=0.)
    assert NeutralEditor.valid(q)
    assert not NeutralEditor.valid(dict(q, outside_mm=.01))
    assert not NeutralEditor.valid(dict(q, inverted_bones=1))


def test_raw_matrices_match_direct_fk_and_skinning():
    import torch
    from openhuman.core.skinning import forward_kinematics, lbs
    from openhuman.datasets.synthetic import generate_synthetic_body_dataset
    from openhuman.trainer.train_body import BodyTrainConfig, BodyTrainer

    dataset = generate_synthetic_body_dataset(num_identities=10, seed=19)
    model, _ = BodyTrainer(BodyTrainConfig(device="cpu", min_global_modes=3, train_skin_pca=False)).train(dataset)
    j = model.num_raw_joint_controls
    assert j and model.num_raw_shape_controls
    state = model.create_state()
    gui = np.random.default_rng(8).normal(0, .35, len(model.gui_control_names)).astype(np.float32)
    model.gui_vector_to_state(state, gui)
    sk = model.archetype.skeleton
    raw = torch.from_numpy(model.compose_raw_controls_np(state)[0])
    local = model.mean_local_translations + (model.joint_pca_matrix @ raw[:j]).reshape(-1, 3)
    world = forward_kinematics(local, model.rest_local_rotations, sk.parent_indices)
    soft = model.mean_vertices + (model.shape_pca_matrix @ raw[j:]).reshape(-1, 3)
    v = lbs(soft, model.identity_weights, world, model.inv_bind_mean).numpy()
    pos = world[:, :3, 3].numpy().copy()
    axis = "XYZ".index(model.archetype.up_axis.upper())
    pos[:, axis] -= v[:, axis].min()
    v[:, axis] -= v[:, axis].min()
    result = model.evaluate_fast_interactive(state, False, False)
    np.testing.assert_allclose(result["vertices"], v, atol=2.e-6)
    c = sk.core_joint_indices
    np.testing.assert_allclose(result["world_joints"][c], pos[c], atol=2.e-6)
    state.joint_deltas = np.zeros_like(pos)
    state.joint_deltas[c[1], 0] = .004
    offset = model.evaluate_fast_interactive(state.clone(), False, False)
    np.testing.assert_allclose(result["vertices"], offset["vertices"], atol=1.e-7)
    assert offset["world_joints"][c[1], 0] - pos[c[1], 0] == pytest.approx(.004, abs=2.e-6)


def test_declared_helper_keeps_rest_offset_under_joint_edits():
    from openhuman.core.specs import JointPlan
    from openhuman.datasets.synthetic import generate_synthetic_body_dataset
    from openhuman.trainer.train_body import BodyTrainConfig, BodyTrainer

    dataset = generate_synthetic_body_dataset(num_identities=8, seed=11)
    model, _ = BodyTrainer(BodyTrainConfig(device="cpu", min_global_modes=3, train_skin_pca=False)).train(dataset)
    # Construct an off-axis follower on the existing synthetic model.
    sk = model.archetype.skeleton
    a, b, h = map(sk.joint_index, ["lowerarm_l", "hand_l", "lowerarm_twist_l"])
    model.archetype.joint_plan = JointPlan(followers={"lowerarm_twist_l": "hand_l"})
    model.mean_local_translations[h, 2] += .02
    col = model.joint_estimator.joint_joint_matrix[:, h]
    col[:] = 0.
    col[a], col[b] = .75, .25
    model._build_symmetric_and_linear_eval_matrices()
    state = model.create_state()
    base = model.evaluate_fast_interactive(state, False, False)["world_joints"]
    np.testing.assert_allclose(base[h]-base[a], model.mean_local_translations[h].numpy(), atol=1.e-6)
    state.uniform_scale = 1.3
    state.joint_deltas = np.zeros_like(base)
    state.joint_deltas[b, 0] = .04
    edited = model.evaluate_fast_interactive(state, False, False)["world_joints"]
    np.testing.assert_allclose(edited[h]/1.3-base[h], [.01, 0., 0.], atol=1.e-6)


def test_bind_offsets_only_follow_eligible_soft_motion():
    from scipy.sparse import csr_matrix

    model = SimpleNamespace(num_raw_joint_controls=1, compose_raw_controls_np=lambda st: (st.controls, None))
    ed = SimpleNamespace(bind_ids=[0, 1], _live=np.array([1]), _soft_reg=csr_matrix(np.eye(1)),
                         parents=[0, 0], body=model, _soft_jac=np.array([[0.], [.002], [0.]]),
                         _reg=csr_matrix([[1.], [1.]]), presets={"p": True}, _bind_reference={})
    state = SimpleNamespace(uniform_scale=2., controls=np.array([.1, .5]), vertex_deltas=None)
    c = SimpleNamespace(body_state=state, linked_body_state=lambda: state,
                        evaluate_body_fast=lambda pose: dict(vertices=np.array([[.1, 0., 0.]]),
                                                              world_joints=np.zeros((2, 3))))
    NeutralEditor._bind_offsets(ed, c, "p", baseline=True)
    initial = state.joint_deltas.copy()
    assert initial[0, 0] == pytest.approx(.05)
    state.controls[0] += 2
    NeutralEditor._bind_offsets(ed, c, "p", baseline=False)
    np.testing.assert_allclose(state.joint_deltas, initial, atol=1.e-8)
    state.controls[1] += 1
    for _ in range(2):
        NeutralEditor._bind_offsets(ed, c, "p", baseline=False)
    np.testing.assert_allclose(state.joint_deltas-initial, [[0., 0., 0.], [0., .002, 0.]], atol=1.e-8)


def test_limit_brackets_interior_collision_before_a_valid_endpoint(tmp_path):
    from openhuman.calibration.controls import fit_control_intervals

    # At full travel the two surfaces have completely passed through one another.
    model = SimpleNamespace(limits={"p": {"joint/paw/0": (-3., 3.)}}, info={}, peer=lambda key: None,
                            center=lambda p, k: 0., evaluate=lambda p, items, link=True: next(iter(items.values()), 0.),
                            quality=lambda p, value, items: dict(crossings=int(2 < value < 2.8)),
                            valid=lambda q: not q["crossings"])
    fit_control_intervals(model, tmp_path)
    import json
    info = json.loads((tmp_path / "editor.json").read_text())
    lo, hi = info["bounds"]["p"]["joint/paw/0"]
    assert lo == -3. and 1.9 < hi < 2.


def test_containment_cpu_and_open_surface():
    mesh = trimesh.creation.box()
    v = np.asarray(mesh.vertices)
    a = SimpleNamespace(skeleton=SimpleNamespace(num_joints=2, joint_names=["a", "b"]),
                        default_skin_weights=np.zeros((len(v), 2)),
                        faces=np.asarray(mesh.faces), vertices=v, num_vertices=len(v))
    ids, faces, joints = next(shells(a))
    oracle = _CPU(v[ids], faces, len(joints))
    d = oracle(v[ids], np.array([[.1, 0., 0.], [.6, .1, 0.]]))
    np.testing.assert_allclose(d, [-.4, .1])
    a.faces = a.faces[:-1]
    with pytest.raises(ValueError, match="closed"):
        list(shells(a))
