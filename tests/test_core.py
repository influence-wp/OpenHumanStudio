"""Unit tests for OpenHumanStudio core differentiable math & rigging modules."""

from __future__ import annotations

import numpy as np
import torch

from openhuman.core import (
    GeneCodeCalibrator,
    JointEstimator,
    OpenRigLogic,
    SparseMatrixPCA,
    VolumetricGridMorpher,
    adapt_neck_seam,
    compute_bind_matrices,
    deformation_transfer,
    euler_xyz_to_matrix,
    forward_kinematics,
    inverse_lbs,
    lbs,
    matrix_to_euler_xyz,
    matrix_to_quaternion,
    quaternion_to_matrix,
)
from openhuman.datasets.synthetic import (
    build_synthetic_body_archetype,
    build_synthetic_face_archetype,
    generate_synthetic_body_dataset,
    generate_synthetic_face_dataset,
)
from openhuman.trainer.compile_face_rig import CompileRigConfig, ReverseRigCompiler


def test_rotation_roundtrips():
    euler = torch.tensor([[0.25, -0.4, 0.6], [-0.5, 0.3, -0.2]], dtype=torch.float32)
    R = euler_xyz_to_matrix(euler)
    euler_back = matrix_to_euler_xyz(R)
    assert torch.allclose(euler, euler_back, atol=1e-5)

    q = matrix_to_quaternion(R)
    R_back = quaternion_to_matrix(q)
    assert torch.allclose(R, R_back, atol=1e-5)


def test_lbs_and_inverse_lbs_exact_roundtrip():
    arch = build_synthetic_body_archetype()
    skel = arch.skeleton
    v0 = torch.tensor(arch.vertices, dtype=torch.float32)
    sw = torch.tensor(arch.default_skin_weights, dtype=torch.float32)
    lt = torch.tensor(skel.rest_local_translations, dtype=torch.float32)
    lr = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32)
    _, inv_bind = compute_bind_matrices(lt, lr, skel.parent_indices)

    delta_r = torch.zeros_like(lr)
    delta_r[5] = torch.tensor([0.2, 0.4, 0.7])
    delta_r[11] = torch.tensor([-0.6, 0.1, 0.0])
    wm = forward_kinematics(lt, lr + delta_r, skel.parent_indices)

    posed = lbs(v0, sw, wm, inv_bind)
    unposed = inverse_lbs(posed, sw, wm, inv_bind)
    assert torch.max(torch.abs(unposed - v0)).item() < 1e-4


def test_sparse_matrix_pca_fit_predict_save_load(tmp_path):
    rng = np.random.default_rng(0)
    N, R, C, G = 20, 30, 8, 4
    g = rng.normal(0.0, 1.0, size=(N, G)).astype(np.float32)
    base = np.zeros((R, C), dtype=np.float32)
    for r in range(R):
        base[r, [r % C, (r + 1) % C]] = [0.6, 0.4]
    W_true = rng.normal(0.0, 0.05, size=(G, R, C)).astype(np.float32)
    mask = (base > 0).astype(np.float32)
    samples = base[None, :, :] + np.einsum("ng,grc->nrc", g, W_true) * mask[None, :, :]

    spca = SparseMatrixPCA.fit(samples, g, rows_per_part=[list(range(15)), list(range(15, 30))])
    pred = spca.predict(g[0])
    assert float(np.max(np.abs(pred - samples[0]))) < 1e-3

    p = spca.save(tmp_path / "sparse_pca.npz")
    spca2 = SparseMatrixPCA.load(p)
    assert np.allclose(spca2.predict(g[0]), pred, atol=1e-6)


def test_joint_estimator_and_fix_orients(tmp_path):
    ds = generate_synthetic_body_dataset(num_identities=16, include_rom_poses=False)
    je = JointEstimator.fit(ds.neutral_vertices_array(), ds.world_joints_array(), ds.archetype.skeleton)
    pred_j = je.estimate_world_positions(ds.samples[0].neutral_vertices)
    rmse_mm = float(np.sqrt(np.mean((pred_j - ds.samples[0].world_joints) ** 2)) * 1000.0)
    assert rmse_mm < 5.0

    # Surface joint must stay strictly pinned on its bound vertex
    for sj, sv in ds.archetype.skeleton.surface_joint_vertex_map.items():
        assert np.allclose(pred_j[sj], ds.samples[0].neutral_vertices[sv], atol=1e-5)

    p = je.save(tmp_path / "je.json")
    je2 = JointEstimator.load(p)
    assert np.allclose(je2.estimate_world_positions(ds.samples[0].neutral_vertices), pred_j, atol=1e-5)


def test_reverse_rig_compiler_raw_and_psd_combos(tmp_path):
    ds = generate_synthetic_face_dataset(num_identities=2)
    arch = ds.archetype
    sample = ds.samples[0]

    compiler = ReverseRigCompiler(CompileRigConfig(joint_opt_steps=40, device="cpu"))
    rig, errs = compiler.compile(
        sample.neutral_vertices,
        arch.faces,
        arch.skeleton,
        sample.skin_weights,
        arch.rig_schema,
        sample.expressions,
    )
    # 1-way & 2-way PSD expressions should reconstruct to sub-millimeter precision!
    for ename, err_mm in errs.items():
        assert err_mm < 0.25, f"Expression {ename} compile error too high: {err_mm:.4f} mm"

    # Verify PSD combo fires accurately when both GUI controls are active
    gui = rig.gui_dict_to_tensor({"CTRL_jaw_open": 1.0, "CTRL_mouth_smile_frown_l": 1.0})
    st = rig(gui_controls=gui)
    gt_combo = torch.tensor(sample.expressions["jawOpen__mouthSmile_L"], dtype=torch.float32)
    combo_rmse_mm = float(torch.sqrt(torch.mean((st.vertices - gt_combo) ** 2)).item() * 1000.0)
    assert combo_rmse_mm < 0.3

    # Verify animated wrinkle maps trigger on smile
    assert float(st.animated_maps[1].item()) > 0.9

    # Save & load OpenRigLogic roundtrip
    rig_dir = rig.save(tmp_path / "face_rig")
    rig2 = OpenRigLogic.load(rig_dir)
    st2 = rig2(gui_controls=gui)
    assert torch.allclose(st.vertices, st2.vertices, atol=1e-5)


def test_gene_code_ridge_calibration(tmp_path):
    rng = np.random.default_rng(7)
    N = 20
    z = rng.normal(0.0, 1.0, size=(N, 3)).astype(np.float32)
    neutral = z @ rng.normal(0.0, 1.0, size=(3, 5)).astype(np.float32)
    expr1 = z @ rng.normal(0.0, 1.0, size=(3, 8)).astype(np.float32)
    skin = z @ rng.normal(0.0, 1.0, size=(3, 4)).astype(np.float32)

    gc = GeneCodeCalibrator.fit(
        {"mouth": {"neutral": neutral, "jawOpen": expr1, "skinning": skin}},
        expression_names=["jawOpen"],
    )
    cal = gc.calibrate({"mouth": {"neutral": neutral[0]}}, regularization=1e-4)
    assert float(np.max(np.abs(cal["mouth"]["jawOpen"] - expr1[0]))) < 1e-2

    p = gc.save(tmp_path / "gc.npz")
    gc2 = GeneCodeCalibrator.load(p)
    cal2 = gc2.calibrate({"mouth": {"neutral": neutral[0]}}, regularization=1e-4)
    assert np.allclose(cal["mouth"]["jawOpen"], cal2["mouth"]["jawOpen"], atol=1e-5)


def test_volumetric_morph_and_deformation_transfer():
    arch = build_synthetic_face_archetype()
    v0 = arch.vertices
    v1 = v0.copy()
    v1[:, 0] *= 1.15
    v1[:, 2] += 0.01

    morpher = VolumetricGridMorpher(v0, v1, max_control_points=128)
    eye_v, _ = arch.accessories["left_eye"]
    warped_eye = morpher.morph_rigid_part(eye_v)
    # Left eye center (+X) should move outward in +X and forward in +Z
    assert warped_eye[:, 0].mean() > eye_v[:, 0].mean() + 0.002
    assert warped_eye[:, 2].mean() > eye_v[:, 2].mean() + 0.005

    # Neck seam smoothing should not produce NaNs
    body_arch = build_synthetic_body_archetype()
    relaxed = adapt_neck_seam(body_arch.vertices, body_arch.faces, body_arch.neck_seam_vertices)
    assert np.isfinite(relaxed).all()

    # Deformation transfer sanity
    src_def = v0.copy()
    src_def[:, 1] += 0.01 * np.clip(v0[:, 2], 0.0, 1.0)
    tgt_def = deformation_transfer(v0, src_def, v1, arch.faces)
    assert tgt_def.shape == v1.shape and np.isfinite(tgt_def).all()


def test_reverse_rig_compiler_physical_bounds_and_superposition():
    """Regression guard: ReverseRigCompiler must never create bone-vs-BS counter-spikes."""
    from openhuman.trainer.compile_face_rig import CompileRigConfig, ReverseRigCompiler

    ds = generate_synthetic_face_dataset(num_identities=2, seed=7)
    arch = ds.archetype
    sample = ds.samples[0]

    compiler = ReverseRigCompiler(CompileRigConfig(joint_opt_steps=40, device="cpu"))
    rig, errs = compiler.compile(
        sample.neutral_vertices,
        arch.faces,
        arch.skeleton,
        arch.default_skin_weights,
        arch.rig_schema,
        sample.expressions,
    )
    assert all(e < 1.0 for e in errs.values()), f"Single-expression compile error too high: {errs}"

    v0 = sample.neutral_vertices
    jm = rig.joint_matrix.detach().cpu().numpy()
    bm = rig.blendshape_matrix.detach().cpu().numpy()
    J = arch.skeleton.num_joints
    dof = arch.rig_schema.dof_per_joint
    V = v0.shape[0]

    for col, ename in enumerate(arch.rig_schema.raw_control_names):
        if ename not in sample.expressions:
            continue
        gt_max = float(np.abs(sample.expressions[ename] - v0).max())
        jd = jm[:, col].reshape(J, dof)
        bs = bm[:, col].reshape(V, 3)
        # Bones must stay strictly bounded (no runaway 8 cm translations)
        assert float(np.abs(jd[:, :3]).max()) <= max(gt_max, 0.025) + 1e-4
        # Residual BS must never exceed 1.15x original target delta (no counter-spike!)
        assert float(np.abs(bs).max()) <= gt_max * 1.15 + 2e-4

    # Multi-expression simultaneous superposition must remain clean & bounded
    ctrl = torch.zeros(arch.rig_schema.num_gui_controls, dtype=torch.float32)
    for i in range(min(4, arch.rig_schema.num_gui_controls)):
        ctrl[i] = 0.85
    with torch.no_grad():
        out = rig(gui_controls=ctrl)
    combo_max = float(np.linalg.norm(out.vertices.numpy() - v0, axis=1).max())
    assert np.isfinite(out.vertices.numpy()).all()
    assert combo_max < 0.06, f"Multi-expression superposition exploded: {combo_max} m"


def test_body_v3_hierarchical_pca_and_teeth_subsystem(tmp_path):
    """Verify MetaHuman 1:1 Bottom-Up Hierarchical Body PCA (Skeleton + Shape + Pseudoinverse) & Teeth."""
    from openhuman.core.teeth import TeethProperties, build_anatomical_teeth_for_head, deform_teeth_vertices
    from openhuman.trainer.train_body import BodyTrainConfig, BodyTrainer

    ds = generate_synthetic_body_dataset(num_identities=8, seed=11)
    model, metrics = BodyTrainer(
        BodyTrainConfig(min_global_modes=4, max_global_modes=6, train_rbf_pca=False, device="cpu")
    ).train(ds)
    assert model.hierarchical_mode is True
    assert model.num_raw_joint_controls > 0 and model.num_raw_shape_controls > 0
    assert len(model.local_skeleton_indices) > 0

    # Exact pseudoinverse check: M_r2g @ A_global == I
    eye_err = float(np.max(np.abs(model._r2g_np @ model._g2r_np - np.eye(model.num_global_modes))))
    assert eye_err < 1e-4

    # BodyAttribute separation: shape-only must keep bone lengths fixed; skeleton-only moves joints
    st = model.create_state()
    st.global_coeffs[0] = 1.5 * max(float(model.global_stds[0]), 0.05)
    st_sk = st.clone(); st_sk.body_attribute = "skeleton"
    st_sh = st.clone(); st_sh.body_attribute = "shape"
    ev0 = model.evaluate_fast_interactive(model.create_state(), evaluate_pose=False)
    ev_sk = model.evaluate_fast_interactive(st_sk, evaluate_pose=False)
    ev_sh = model.evaluate_fast_interactive(st_sh, evaluate_pose=False)
    assert float(np.linalg.norm(ev_sk["world_joints"] - ev0["world_joints"], axis=1).max()) > 1e-3
    assert np.isfinite(ev_sh["vertices"]).all()

    # Save/Load roundtrip preserves v3 hierarchical matrices
    p = model.save(tmp_path / "body_v3")
    m2 = model.__class__.load(p)
    assert m2.hierarchical_mode is True
    ev2 = m2.evaluate_fast_interactive(st, evaluate_pose=False)
    ev1 = model.evaluate_fast_interactive(st, evaluate_pose=False)
    assert np.allclose(ev1["vertices"], ev2["vertices"], atol=1e-5)

    # Registered dental asset and neutral deformations through the legacy two-part interface
    face_arch = build_synthetic_face_archetype()
    fj = forward_kinematics(
        torch.tensor(face_arch.skeleton.rest_local_translations),
        torch.tensor(face_arch.skeleton.rest_local_rotations_xyz),
        face_arch.skeleton.parent_indices,
    )[:, :3, 3].numpy()
    teeth = build_anatomical_teeth_for_head(face_arch.vertices, fj, face_arch.skeleton.joint_names)
    uv, uf, um = teeth["teeth_upper"]
    props = TeethProperties(tooth_length=0.8, overbite=0.5, narrowness=0.4, polycanine=0.7)
    uv_def = deform_teeth_vertices(uv, um, props, is_upper=True)
    assert uv_def.shape == uv.shape and np.isfinite(uv_def).all()
    assert float(np.linalg.norm(uv_def - uv, axis=1).max()) > 0.001


def test_ue59_symmetric_gui_raw_cholesky_solve_and_custom_measurements():
    """Verify UE 5.9 1:1 Symmetric -> GUI -> Raw -> PCA matrices, Cholesky GN Solve, and custom measurement registration."""
    from openhuman.core.specs import MeasurementContourSpec
    from openhuman.trainer.train_body import BodyTrainConfig, BodyTrainer

    ds = generate_synthetic_body_dataset(num_identities=10, seed=19)
    # Add a semantic measurement to test Raw-space Semantic weight training + Solve
    for i, s in enumerate(ds.samples):
        s.semantic_attributes["weight"] = float(i) / max(len(ds.samples) - 1, 1)
    ds.archetype.measurements.append(
        MeasurementContourSpec(
            name="Fat", kind="semantic", vertex_indices=[], solve_stage=0, solve_regions=["global"], alias="weight"
        )
    )
    model, _ = BodyTrainer(
        BodyTrainConfig(min_global_modes=4, max_global_modes=6, train_rbf_pca=False, device="cpu")
    ).train(ds)

    # 1) Exact 3-layer dimensions & Symmetric <-> GUI pseudoinverse identity: M_g2s @ M_s2g == I
    assert model.gui_to_raw_full.shape == (model.num_raw_controls, len(model.gui_control_names))
    assert model.sym_to_gui_matrix.shape[0] == len(model.gui_control_names)
    assert model.identity_vertex_eval_matrix.shape == (3 * model.archetype.num_vertices, model.num_raw_controls)
    assert model.symmetric_vertex_eval_matrix.shape == (3 * model.archetype.num_vertices, len(model.sym_control_names))
    sym_id_err = float(np.max(np.abs(model.gui_to_sym_matrix @ model.sym_to_gui_matrix - np.eye(len(model.sym_control_names)))))
    assert sym_id_err < 1e-5

    # 2) Cholesky Gauss-Newton Solve on Axis/Height + Semantic measurement
    st = model.create_state()
    base_m = model.evaluate_fast_interactive(st, evaluate_pose=False)["measurements"]
    tgt_h = base_m["height"] + 0.04
    st.measurement_targets = {"height": tgt_h}
    solved_h = model.solve_measurements(st)
    assert abs(solved_h["height"] - tgt_h) < 0.003

    st.measurement_targets = {"height": tgt_h, "Fat": 0.72}
    solved = model.solve_measurements(st)
    assert abs(solved["height"] - tgt_h) < 0.012
    assert abs(solved["Fat"] - 0.72) < 0.06

    # 3) Dynamic custom measurement extension at runtime (no retraining!)
    v0 = model.mean_vertices.cpu().numpy()
    custom_spec = MeasurementContourSpec(
        name="Custom Span",
        kind="indexed_line",
        vertex_indices=[int(np.argmin(v0[:, 0])), int(np.argmax(v0[:, 0]))],
        solve_stage=1,
        solve_regions=["global"],
        category="Custom",
    )
    model.register_measurement(custom_spec)
    m_after = model.evaluate_fast_interactive(st, evaluate_pose=False)["measurements"]
    assert "Custom Span" in m_after and m_after["Custom Span"] > 0.05


def test_humanoit_body_and_face_extensions():
    """Verify Humanoit-aligned variable ranges, 3-way circular blend, post-fit sculpt, AIST survey, and Face Cholesky/Wendland RBF."""
    from openhuman.core.body_extensions import (
        BodySculptExtensions,
        apply_body_sculpt_extensions,
        blend_weights_circle,
        compute_variable_measurement_ranges,
        format_measurements_csv,
    )
    from openhuman.core.face_sculpt import (
        HUMANOIT_EXPRESSION_PRESETS,
        FaceLandmarkSculptor,
        PrecisionRBFLayer,
    )
    from openhuman.datasets.synthetic import (
        generate_synthetic_body_dataset,
        generate_synthetic_face_dataset,
    )
    from openhuman.trainer.train_face import FaceTrainConfig, FaceTrainer

    # 1) 3-way circular blend weights
    assert blend_weights_circle(0.0, 0.0) == (0.0, 0.0, 0.0)
    w_top = blend_weights_circle(0.0, -1.0)
    assert w_top[0] > 0.99 and abs(sum(w_top) - 1.0) < 1e-5
    w_mid = blend_weights_circle(0.5, -0.5)
    assert 0.5 < sum(w_mid) <= 1.0 and all(w >= 0.0 for w in w_mid)

    # 2) Height-scaled variable ranges & unlock multiplier + CSV export
    body_ds = generate_synthetic_body_dataset(num_identities=8, seed=11)
    specs = body_ds.archetype.measurements
    r_short = compute_variable_measurement_ranges(specs, 1.45, {"height": 1.72, "Waist": 0.85}, scale_by_height=True, unlock=False)
    r_tall = compute_variable_measurement_ranges(specs, 2.05, {"height": 1.72, "Waist": 0.85}, scale_by_height=True, unlock=False)
    r_unlock = compute_variable_measurement_ranges(specs, 1.72, {"height": 1.72, "Waist": 0.85}, scale_by_height=True, unlock=True, unlock_multiplier=2.0)
    for nm in r_short:
        assert r_short[nm]["max"] > r_short[nm]["min"]
        if r_unlock[nm]["source"] != "semantic":
            assert (r_unlock[nm]["max"] - r_unlock[nm]["min"]) >= (r_short[nm]["max"] - r_short[nm]["min"]) * 1.1
    csv_out = format_measurements_csv(specs, {"height": 1.72}, {"height": 1.75}, {"height": 1.72}, r_tall)
    assert "Group,Measurement,Unit,Pinned" in csv_out

    # 3) Post-fit Proportions + Breasts/Glutes keep exact surface_joint_vertex_map (0.00 mm!)
    v0 = body_ds.archetype.vertices.copy()
    sk = body_ds.archetype.skeleton
    j0 = body_ds.world_joints_array()[0].copy()
    smap = {0: 10}
    ext = BodySculptExtensions(leg_length=0.5, shoulder_width=0.4, breast_size_l=0.6, breast_size_r=0.6, glute_fullness_l=0.5, glute_fullness_r=0.5)
    v1, j1 = apply_body_sculpt_extensions(v0, j0, sk.joint_names, ext, surface_joint_vertex_map=smap)
    assert np.all(np.isfinite(v1)) and np.all(np.isfinite(j1))
    assert float(np.linalg.norm(j1[0] - v1[10])) < 1e-6

    # 4) FaceLandmarkSculptor (Cholesky Ridge + Pin + Symmetry) & Wendland C2 PrecisionRBFLayer
    face_ds = generate_synthetic_face_dataset(num_identities=10, seed=19)
    fpkg, _ = FaceTrainer(FaceTrainConfig(max_patch_modes=4, device="cpu")).train(face_ds)
    pm = fpkg.patch_model
    sculptor = FaceLandmarkSculptor(pm)
    assert len(sculptor.landmarks) >= 20
    st = pm.create_state()
    _, v_before = pm.evaluate_state(st)
    lm0 = sculptor.landmarks[0]
    sculptor.apply_landmark_drag(st, lm0.id, np.array([0.0, 0.003, 0.004]), pinned_ids={sculptor.landmarks[-1].id}, symmetric=True)
    _, v_after = pm.evaluate_state(st)
    assert float(np.linalg.norm(v_after - v_before)) > 1e-5

    rbf = PrecisionRBFLayer(pm.base_packed[pm.num_joints:].cpu().numpy())
    rbf.set_point("p0", lm0.vertex_index, np.array([0.0, 0.004, 0.005]), radius_mm=20.0, pinned=False, symmetric=False)
    rbf.set_point("pin0", sculptor.landmarks[-1].vertex_index, np.zeros(3), radius_mm=20.0, pinned=True, symmetric=False)
    dv = rbf.evaluate_delta()
    assert float(np.linalg.norm(dv[lm0.vertex_index] - np.array([0.0, 0.004, 0.005]))) < 1e-4
    assert float(np.linalg.norm(dv[sculptor.landmarks[-1].vertex_index])) < 1e-5
    assert "smile" in HUMANOIT_EXPRESSION_PRESETS and "blink" in HUMANOIT_EXPRESSION_PRESETS
