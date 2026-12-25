"""Full end-to-end pipeline test: Train -> Conform -> Sculpt -> Regenerate Rig -> Anim Drive -> Export GLB."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from openhuman.anim_driver import CurvePlayer, CurveRetargeter, RigFitConfig, RigLogicFitter
from openhuman.conformer import BodyConformConfig, FaceConformConfig
from openhuman.core import BodyModel
from openhuman.datasets import (
    CustomFolderLoader,
    generate_synthetic_body_dataset,
    generate_synthetic_face_dataset,
)
from openhuman.rigger import CharacterEditor, RigRegenerator, export_glb, export_openrig_bundle
from openhuman.trainer import (
    BodyTrainConfig,
    BodyTrainer,
    FaceTrainConfig,
    FaceTrainer,
    TrainedFacePackage,
)


def test_mhr_auxiliary_names():
    from openhuman.datasets.mhr_body import _mhr_rig_name

    assert _mhr_rig_name("l_uparm") == "l_uparm"
    assert _mhr_rig_name("l_uparm_twist1_proc") == "bd_uparm_twist1_proc_l"
    assert _mhr_rig_name("r_wrist_twist") == "bd_wrist_twist_r"
    assert _mhr_rig_name("c_neck_twist0_proc") == "bd_c_neck_twist0_proc"
    assert _mhr_rig_name("l_thumb_null") == "bd_thumb_null_l"
    assert _mhr_rig_name("bd_upperarm_out_l") == "bd_upperarm_out_l"


def test_mhr_metahuman_regions():
    model_dir = Path(__file__).resolve().parents[1] / "outputs/industrial_v2/models/body_model"
    if not (model_dir / "body_model_meta.json").exists():
        pytest.skip("Requires the trained metacha body model")
    model = BodyModel.load(model_dir)
    if not model.archetype.name.startswith(("metacha", "meta_mhr")):
        pytest.skip("Requires the trained metacha body model")
    expected = set("head neck_01 shoulders spine_04 spine_03 back pelvis gluteus groin".split())
    for part in "bicep elbow forearm wrist hand thigh knee calf foot".split():
        expected.update((part + "_l", part + "_r"))
    assert len(model.region_names) == 27
    assert set(model.region_names) == expected
    skeleton = model.archetype.skeleton
    assert len(set(skeleton.joint_names)) == skeleton.num_joints
    core = set(skeleton.core_joint_indices)
    dependent = set(skeleton.dependent_joint_indices)
    surface = set(skeleton.surface_joint_vertex_map)
    assert len(core) + len(dependent) + len(surface) == skeleton.num_joints
    assert core | dependent | surface == set(range(skeleton.num_joints))
    assert all(not skeleton.joint_names[j].startswith("bd_") for j in core)
    assert all(set(indices) <= core for indices in model.region_to_joints.values())
    counts = {r: len(cols) for r, cols in model.skeleton_pca_controls.items() if cols}
    expected_counts = dict(pelvis=3, neck_01=1, spine_03=1)
    for side in ("l", "r"):
        for region in ("bicep", "forearm", "thigh", "calf"):
            expected_counts[region + "_" + side] = 1
        expected_counts["hand_" + side] = 11
        expected_counts["foot_" + side] = 3
    expected_counts["shoulders"] = 3
    assert counts == expected_counts
    neutral = model.evaluate_fast_interactive(model.create_state(), evaluate_pose=False)
    joints = neutral["world_joints"]
    for j, v in skeleton.surface_joint_vertex_map.items():
        np.testing.assert_allclose(joints[j], neutral["vertices"][v], atol=1e-6)
    for j in dependent:
        if "_null" in skeleton.joint_names[j]:
            length = np.linalg.norm(joints[j] - joints[skeleton.parent_indices[j]])
            assert length == pytest.approx(np.linalg.norm(model._mean_lt_np[j]), abs=1e-6)
    for side in ("l", "r"):
        shoulder = skeleton.joint_names.index(side + "_uparm")
        elbow = skeleton.joint_names.index(side + "_lowarm")
        assert model.region_to_joints["bicep_" + side] == [elbow]
        col, = model.skeleton_pca_controls["bicep_" + side]
        dt = model._jm_np[:, col].reshape(-1, 3)
        assert np.linalg.norm(dt[elbow]) > 0.001
        np.testing.assert_allclose(dt[shoulder], 0, atol=1e-7)
        np.testing.assert_allclose(dt[list(surface)], 0, atol=1e-7)
        for k in range(5):
            twist = skeleton.joint_names.index(f"bd_uparm_twist{k}_proc_{side}")
            np.testing.assert_allclose(dt[twist], dt[elbow] * (k / 4), atol=1e-6)
    for i, name in enumerate(skeleton.joint_names):
        if "_twist" in name or "_null" in name:
            assert name.startswith("bd_")
            assert not skeleton.is_bd_corrective(i)
    coverage = np.zeros(model.archetype.num_vertices)
    for region in model.archetype.regions:
        coverage[region.vertex_indices] += region.weights
    assert np.all(coverage > 0)
    for spec in model.archetype.measurements:
        assert not {"breast_l", "breast_r"}.intersection(spec.solve_regions)


def test_mhr_raw_deformation_is_independent_of_gui_decomposition():
    path = Path(__file__).resolve().parents[1] / "outputs/industrial_v2/models/body_model"
    if not (path / "body_model_meta.json").exists():
        pytest.skip("Requires the trained metacha body model")
    model = BodyModel.load(path)
    state = model.create_state()
    state.global_coeffs[0] = 1.0
    raw, _ = model.compose_raw_controls_np(state)
    local = model.create_state()
    model.gui_vector_to_state(local, np.r_[np.zeros_like(state.global_coeffs), raw])
    for key in ("vertices", "world_joints"):
        a = model.evaluate_fast_interactive(state, evaluate_pose=False)[key]
        b = model.evaluate_fast_interactive(local, evaluate_pose=False)[key]
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_mhr_surface_arm_measurements():
    from openhuman.core.body_model import compute_measurement, compute_measurement_np
    from openhuman.core.specs import MeasurementContourSpec
    from openhuman.datasets.mhr_body import sample_surface_line

    path = Path(__file__).resolve().parents[1] / "outputs/industrial_v2/models/body_model"
    if not (path / "body_model_meta.json").exists():
        pytest.skip("Requires the trained metacha body model")
    model = BodyModel.load(path)
    arch = model.archetype
    for name in ("Upper Arm Length", "Lower Arm Length"):
        spec = next(m for m in arch.measurements if m.name == name)
        assert len(spec.triangle_samples) == 16
        assert {"joint_bicep_l", "joint_forearm_l", "forearm_l", "wrist_l"} <= set(spec.solve_regions)
        line = MeasurementContourSpec.from_dict(spec.to_dict())
        line.triangle_samples = sample_surface_line(arch.vertices, arch.faces, *line.vertex_indices)
        v = model.mean_vertices.detach().clone().requires_grad_(True)
        value = compute_measurement(v, line)
        value.backward()
        xyz = v.detach().numpy()
        assert value.item() == pytest.approx(compute_measurement_np(xyz, spec), abs=1e-6)
        assert value.item() > np.linalg.norm(xyz[spec.vertex_indices[0]] - xyz[spec.vertex_indices[-1]])
        matrix = model.symmetric_vertex_eval_matrix
        _, jac = model._eval_measurement_and_jacobian_sym(xyz, None, spec, matrix, None)
        np.testing.assert_allclose(jac, v.grad.numpy().ravel() @ matrix, atol=1e-6)


@pytest.mark.parametrize("peak", [
    0.39,
    pytest.param(0.5377, marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="metacha axillary faces reverse at the upper girth limit"
    )),
])
def test_mhr_bicep_transition_with_pinned_arm_lengths(peak):
    path = Path(__file__).resolve().parents[1] / "outputs/industrial_v2/models/body_model"
    if not (path / "body_model_meta.json").exists():
        pytest.skip("Requires the trained metacha body model")
    model = BodyModel.load(path)
    state = model.create_state()
    state.measurement_targets = {"Height": 1.784, "Upper Arm Length": 0.313,
                                 "Lower Arm Length": 0.253, "Forearm": 0.246}

    def evaluate():
        model.solve_measurements(state, return_measurements=False)
        return model.evaluate_fast_interactive(state, evaluate_pose=False, compute_measurements=True)

    def normals(v):
        a, b, c = v[model.archetype.faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    base = evaluate()
    v = base["vertices"]
    n = normals(v)
    names = model.archetype.skeleton.joint_names
    shoulder, elbow = base["world_joints"][[names.index("l_uparm"), names.index("l_lowarm")]]
    axis = elbow - shoulder
    depth = (v - shoulder) @ axis / (axis @ axis)
    radius = np.linalg.norm(v - shoulder - depth[:, None] * axis, axis=1)
    section = (radius < 0.085) & (v[:, 0] > 0.175)
    for target in (0.248, peak, 0.248):
        state.measurement_targets["Bicep"] = target
        result = evaluate()
        w = result["vertices"]
        assert np.all((n * normals(w)).sum(axis=1) >= 0)
        assert abs(result["measurements"]["Bicep"] - target) < 0.01
        dr = np.linalg.norm(w - shoulder - ((w - shoulder) @ axis / (axis @ axis))[:, None] * axis, axis=1) - radius
        near, middle = [np.median(dr[section & (abs(depth - t) < 0.05)]) for t in (0.4, 0.5)]
        assert abs(near - middle) < 0.008


def test_face_surface_joint_follows_edited_vertex_without_adding_a_pca_feature():
    ds = generate_synthetic_face_dataset(num_identities=4, seed=19)
    arch = ds.archetype
    sk = arch.skeleton
    j = sk.num_joints - 1
    v = int(arch.vertices[:, 2].argmax())
    sk.core_joint_indices.remove(j)
    sk.surface_joint_vertex_map[j] = v
    for sample in ds.samples:
        sample.expressions.clear()
        sample.world_joints[j] = sample.neutral_vertices[v]
    cfg = FaceTrainConfig(max_patch_modes=2, train_face_skin_pca=False, device="cpu")
    pkg, _ = FaceTrainer(cfg).train(ds)
    model = pkg.patch_model
    assert all(j not in patch.packed_indices for patch in model.patches)
    assert pkg.base_rig.skeleton.surface_joint_vertex_map == {j: v}
    np.testing.assert_array_equal(pkg.base_rig.skin_weights.detach().cpu().numpy(), arch.default_skin_weights)
    state = model.create_state()
    state.translations[model.patch_names.index("nose")][1] += .006
    joints, vertices = model.evaluate_state(state)
    assert np.linalg.norm(vertices[v] - model.base_packed[model.num_joints + v].cpu().numpy()) > 1e-5
    np.testing.assert_allclose(joints[j], vertices[v], atol=1e-7)


def test_face_region_transform_and_undo():
    ds = generate_synthetic_face_dataset(num_identities=8, seed=19)
    pkg, _ = FaceTrainer(FaceTrainConfig(max_patch_modes=4, device="cpu")).train(ds)
    editor = CharacterEditor(face_package=pkg)
    pm, state = pkg.patch_model, editor.face_state
    left, right = (pm.patch_names.index(name) for name in ("eye_l", "eye_r"))
    editor.set_face_gizmo_translation("eye_l", [0.002, 0.001, 0], symmetric=False)
    editor.set_face_patch_slider("nose", 0, 0.7)
    _, before = pm.evaluate_state(state)
    editor.push_face_undo()
    editor.set_face_gizmo_rotation("eye_l", [5, 8, -3], symmetric=False)
    _, after = pm.evaluate_state(state)
    assert np.max(np.abs(after - before)) > 1e-5
    patch = pm.patches[left]
    outside = np.ones(pm.num_vertices, dtype=bool)
    outside[patch.packed_indices[patch.packed_indices >= pm.num_joints] - pm.num_joints] = False
    # Each of the three seam smoothing passes can reach one more ring of neighbours.
    src, dst = pm.nbr_src.cpu().numpy(), pm.nbr_dst.cpu().numpy()
    for _ in range(3):
        outside[dst[~outside[src]]] = False
    assert outside.any()
    np.testing.assert_array_equal(after[outside], before[outside])
    np.testing.assert_array_equal(state.rotations_xyz[right], 0)
    editor.set_face_gizmo_rotation("eye_l", [5, 8, -3], symmetric=True)
    np.testing.assert_allclose(np.rad2deg(state.rotations_xyz[right]), [5, -8, 3], atol=1e-5)
    np.testing.assert_array_equal(state.translations[right], 0)
    assert editor.undo_face()
    np.testing.assert_allclose(pm.evaluate_state(editor.face_state)[1], before, atol=1e-7)


def test_full_end_to_end_pipeline(tmp_path):
    # 1. Generate synthetic datasets & verify CustomFolderLoader save/load roundtrip
    body_ds = generate_synthetic_body_dataset(num_identities=14, include_rom_poses=True)
    face_ds = generate_synthetic_face_dataset(num_identities=12)

    body_dir = CustomFolderLoader.save_body(body_ds, tmp_path / "custom_body_ds")
    face_dir = CustomFolderLoader.save_face(face_ds, tmp_path / "custom_face_ds")
    body_ds_loaded = CustomFolderLoader.load_body(body_dir)
    face_ds_loaded = CustomFolderLoader.load_face(face_dir)
    assert body_ds_loaded.num_samples == 14
    assert face_ds_loaded.num_samples == 12

    # 2. Train BodyModel (including adaptive skinning + adaptive RBF)
    body_model, b_metrics = BodyTrainer(
        BodyTrainConfig(train_rbf_pca=True, rbf_opt_steps=40, device="cpu")
    ).train(body_ds_loaded)
    assert b_metrics.shape_recon_rmse_mm < 5.0
    assert b_metrics.joint_estimator_rmse_mm < 5.0
    assert b_metrics.rbf_pose_rmse_after_mm < b_metrics.rbf_pose_rmse_before_mm

    body_model.save(tmp_path / "body_model")
    body_model = BodyModel.load(tmp_path / "body_model")

    # 3. Train FacePackage (PatchBlendModel + Reverse RigLogic Compiler + GeneCode)
    face_pkg, f_metrics = FaceTrainer(
        FaceTrainConfig(compile_base_joint_steps=30, compile_per_id_joint_steps=10, device="cpu")
    ).train(face_ds_loaded)
    assert f_metrics.neutral_recon_rmse_mm < 2.0
    assert f_metrics.mean_expression_compile_rmse_mm < 0.5

    face_pkg.save(tmp_path / "face_pkg")
    face_pkg = TrainedFacePackage.load(tmp_path / "face_pkg")

    # 4. Conform to unseen held-out body & face meshes
    editor = CharacterEditor(body_model=body_model, face_package=face_pkg)
    unseen_body = generate_synthetic_body_dataset(num_identities=1, include_rom_poses=False, seed=777).samples[0]
    b_rep = editor.conform_body(
        unseen_body.neutral_vertices,
        target_faces=body_ds.archetype.faces,
        config=BodyConformConfig(icp_outer_iters=4, icp_inner_steps=15, refine_outer_iters=2, refine_inner_steps=15, device="cpu"),
    )
    assert b_rep.final_rmse_mm < b_rep.initial_rmse_mm

    unseen_face = generate_synthetic_face_dataset(num_identities=1, seed=777).samples[0]
    f_rep = editor.conform_face(
        unseen_face.neutral_vertices,
        target_faces=face_ds.archetype.faces,
        config=FaceConformConfig(icp_outer_iters=4, icp_inner_steps=15, refine_outer_iters=2, refine_inner_steps=15, device="cpu"),
    )
    assert f_rep.final_rmse_mm < f_rep.initial_rmse_mm

    # 5. Measurement solving & face gizmo sculpting
    base_h = editor.evaluate_body(evaluate_pose=False)["measurements"]["height"]
    solved = editor.set_body_measurement_targets({"height": base_h + 0.04}, solve=True)
    assert abs(solved["height"] - (base_h + 0.04)) < 0.01
    editor.scale_face_gizmo("nose", 1.15)

    # 6. Regenerate full Body & Face Rigs + Export OpenRig & standard glTF 2.0 (.glb)
    char = RigRegenerator.regenerate(
        name="hero_test",
        body_model=body_model,
        body_state=editor.body_state,
        face_package=face_pkg,
        face_state=editor.face_state,
        use_deformation_transfer=True,
    )
    assert char.body_rig is not None and char.face_rig is not None
    assert "left_eye" in char.face_accessories

    export_openrig_bundle(char, tmp_path / "hero.openrig")
    body_glb = export_glb(char.body_rig, tmp_path / "hero_body.glb", bake_morph_targets=False)
    face_glb = export_glb(char.face_rig, tmp_path / "hero_face.glb", bake_morph_targets=True)
    assert body_glb.stat().st_size > 1000
    assert face_glb.stat().st_size > 1000

    # Verify exported GLB is valid and loadable by standard 3D parser (trimesh)
    loaded_scene = trimesh.load(str(face_glb))
    assert loaded_scene is not None

    # 7. Drive regenerated Face RigLogic with animation curves + Inverse RigLogic Fitting + Retargeter
    player = CurvePlayer(char.face_rig, device="cpu")
    clip = player.generate_rom_clip(frames_per_control=4)
    anim = player.evaluate_clip(clip)
    assert anim["vertices"].shape[0] == clip.num_frames

    fitter = RigLogicFitter(char.face_rig, RigFitConfig(steps=60, device="cpu"))
    fitted_clip, fit_rmse = fitter.fit_meshes(anim["vertices"][:12])
    assert fit_rmse < 2.0

    g_min = char.face_rig.gui_min.numpy()
    g_max = char.face_rig.gui_max.numpy()
    src_vals = np.random.default_rng(1).uniform(0, 1, size=(60, 10)).astype(np.float32)
    tgt_vals = np.clip(clip.values[:1].repeat(60, axis=0) * 0.5 + 0.1, g_min, g_max)
    ret = CurveRetargeter([f"SRC_{i}" for i in range(10)], char.face_rig.schema.gui_control_names, g_min, g_max)
    ret_rmse = ret.fit_pairs(src_vals, tgt_vals, epochs=80, device="cpu")
    assert ret_rmse < 0.05


def test_non_humanoid_single_archetype_rig(tmp_path: Path) -> None:
    """Verify Non-Humanoid Single-Archetype Rig (N=1, 0 PCA modes): bone proportions + Gizmo + RigLogic."""
    from openhuman.datasets.creature_cyclops import build_cyclops_creature_dataset

    ds = build_cyclops_creature_dataset(num_identities=1, seed=7)
    assert ds.archetype.character_type == "creature"
    assert ds.archetype.symmetry_mode == "asymmetric"
    assert len(ds.archetype.organs) == 5

    trainer = FaceTrainer(FaceTrainConfig(compile_base_joint_steps=25, device="cpu"))
    pkg, metrics = trainer.train(ds)
    assert metrics.total_patch_dimensions == 0  # single-archetype N=1 mode has 0 PCA dims
    assert metrics.mean_expression_compile_rmse_mm < 1.0

    # Save & reload OrganSpec + single-archetype package
    pkg.save(tmp_path / "cyclops_n1")
    pkg2 = TrainedFacePackage.load(tmp_path / "cyclops_n1")
    assert pkg2.patch_model.archetype.character_type == "creature"
    assert len(pkg2.patch_model.archetype.organs) == 5

    # Sculpt via bone-chain proportions + asymmetric Gizmo, then regenerate & animate!
    st = pkg2.patch_model.create_state()
    j0, v0 = pkg2.patch_model.evaluate_state(st)
    st.bone_proportion_scales["ear_r_length"] = 1.50
    st.bone_proportion_scales["horn_l_length"] = 1.40
    pkg2.patch_model.scale_gizmo(st, "jaw_chin", 1.12, symmetric=False)
    j1, v1 = pkg2.patch_model.evaluate_state(st)

    # Right ear tip (joint 10) and left horn tip (joint 12) stretched cleanly; central eye stayed rigid
    assert float(np.linalg.norm(j1[10] - j0[10])) > 0.02
    assert float(np.linalg.norm(j1[12] - j0[12])) > 0.02

    rig, _ = pkg2.regenerate_face_rig(st, apply_deformation_transfer_for_deltas=False)
    # Central cyclops eyeball (joint 3, pure_rotation=True) must have 0 translation across all controls!
    eye_trans_rows = rig.joint_matrix.detach().cpu().numpy()[3 * 6 : 3 * 6 + 3, :]
    assert float(np.max(np.abs(eye_trans_rows))) < 1e-6

    out = rig(gui_controls=rig.gui_dict_to_tensor({"CTRL_jaw_roar": 1.0, "CTRL_snarl": 1.0, "CTRL_ear0_twitch": 1.0, "CTRL_eye0_blink": 1.0}))
    assert out.vertices.shape == v1.shape
    assert float(np.max(np.abs(out.vertices.detach().cpu().numpy() - v1))) > 0.01


def test_non_humanoid_multivariant_and_arkit_retarget(tmp_path: Path) -> None:
    """Verify Multi-Variant Creature Patch PCA + CharacterEditor + Cross-Species ARKit->Cyclops CurveRetargeter."""
    from openhuman.datasets.creature_cyclops import (
        build_cyclops_creature_dataset,
        train_arkit_to_cyclops_retargeter,
    )

    ds = build_cyclops_creature_dataset(num_identities=8, seed=11)
    trainer = FaceTrainer(
        FaceTrainConfig(max_patch_modes=4, compile_base_joint_steps=20, compile_per_id_joint_steps=8, max_identities_for_full_compile=4, device="cpu")
    )
    pkg, metrics = trainer.train(ds)
    assert metrics.total_patch_dimensions > 0
    assert metrics.neutral_recon_rmse_mm < 5.0

    arkit_names = [
        "CTRL_eyeBlinkLeft", "CTRL_eyeBlinkRight", "CTRL_eyeWideLeft", "CTRL_eyeWideRight",
        "CTRL_browDownLeft", "CTRL_browDownRight", "CTRL_browInnerUp", "CTRL_browOuterUpRight",
        "CTRL_jawOpen", "CTRL_noseSneerLeft", "CTRL_noseSneerRight", "CTRL_mouthSmileLeft", "CTRL_mouthSmileRight",
    ]
    ret = train_arkit_to_cyclops_retargeter(arkit_names, seed=11)
    editor = CharacterEditor(creature_package=pkg, creature_retargeter=ret)

    # Human bilateral blink drives single central cyclops eye0_blink!
    mapped = editor.retarget_arkit_to_creature({"CTRL_eyeBlinkLeft": 1.0, "CTRL_eyeBlinkRight": 1.0})
    assert mapped["CTRL_eye0_blink"] > 0.70

    # Human jawOpen + noseSneer drives creature jaw_roar + snarl!
    mapped2 = editor.retarget_arkit_to_creature({"CTRL_jawOpen": 1.0, "CTRL_noseSneerLeft": 1.0, "CTRL_noseSneerRight": 1.0})
    assert mapped2["CTRL_jaw_roar"] > 0.70
    assert mapped2["CTRL_snarl"] > 0.70

    ev = editor.evaluate_creature(with_expressions=True)
    assert ev["vertices"].shape == ds.archetype.vertices.shape
    assert ev["world_joints"].shape == (20, 3)


def test_rbf_no_dilution_and_posed_neutral_conform():
    """Verify RBF fixes (no zero-sample dilution, zero rest column) + posed-neutral Conform WITHOUT forced Unpose."""
    from openhuman.conformer.body_conformer import BodyConformConfig, BodyConformer
    from openhuman.trainer.train_body import BodyTrainConfig, BodyTrainer

    # Only 4 of 10 identities have ROM poses -> verifies BUG #1 fix (no 4/10 dilution!)
    ds = generate_synthetic_body_dataset(num_identities=10, include_rom_poses=True, seed=23)
    for i in range(4, 10):
        ds.samples[i].pose_frames = []

    model, metrics = BodyTrainer(
        BodyTrainConfig(min_global_modes=4, max_global_modes=6, train_rbf_pca=True, rbf_opt_steps=40, device="cpu")
    ).train(ds)
    assert model.rbf_pca is not None
    assert metrics.rbf_pose_rmse_after_mm < metrics.rbf_pose_rmse_before_mm * 0.5

    # Verify BUG #2 fix: rest pose column produces ZERO distortion at neutral!
    st0 = model.create_state()
    rbf_m = model.predict_rbf_joint_matrix(st0.global_coeffs)
    for solver in model.archetype.rig_schema.rbf_solvers:
        for pn, ci in zip(solver.pose_names, solver.pose_control_indices):
            if pn.lower() in ("rest", "neutral"):
                assert float(np.max(np.abs(rbf_m[:, ci]))) < 1e-6

    # Create a custom non-standard posed target body (arms raised in custom stance!)
    target_state = model.create_state()
    target_state.global_coeffs[0] = 0.8 * max(float(model.global_stds[0]), 0.05)
    skel = model.archetype.skeleton
    j_arm_l = next((i for i, n in enumerate(skel.joint_names) if "upperarm" in n.lower()), 1)
    custom_pose = np.zeros((skel.num_joints, 3), dtype=np.float32)
    custom_pose[j_arm_l, 2] = 0.45
    target_state.conformed_pose_rotations_xyz = custom_pose
    target_v = model.evaluate_fast_interactive(target_state, evaluate_pose=False)["vertices"]

    # Conform WITH pose solving and keep_conformed_pose=True (NO forced Unpose!)
    conformer = BodyConformer(
        model,
        BodyConformConfig(
            icp_outer_iters=4, icp_inner_steps=15, refine_outer_iters=2, refine_inner_steps=10,
            solve_pose=True, keep_conformed_pose=True, device="cpu",
        ),
    )
    conformed_state, rep = conformer.conform(target_v, same_topology=True)
    assert rep.final_rmse_mm < rep.initial_rmse_mm
    assert conformed_state.conformed_pose_rotations_xyz is not None
    assert conformed_state.pose_blend == 0.0

    # Sculpt height right on top of the conformed custom-stance character!
    h0 = model.evaluate_fast_interactive(conformed_state, evaluate_pose=False)["measurements"]["height"]
    conformed_state.measurement_targets = {"height": h0 + 0.03}
    solved = model.solve_measurements(conformed_state)
    assert abs(solved["height"] - (h0 + 0.03)) < 0.008

    # Even a legacy model trained with RBF exports a passive body bind.
    rig = model.build_character_rig(conformed_state)
    assert not rig.schema.rbf_solvers and not rig.schema.twist_swings
    assert rig.neutral_vertices.shape == target_v.shape
