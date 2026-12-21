"""One-command end-to-end OpenHumanStudio pipeline runner.

Demonstrates the complete MetaHuman-inspired, UE-free lifecycle on open-source or custom datasets:
  1. Load Dataset (synthetic | ict-facekit | anny | custom folder)
  2. Train BodyModel (JointEstimator + Global/Regional PCA + Skinning SparsePCA + RBF SparsePCA)
  3. Train FacePackage (PatchBlendModel + Reverse RigLogic Compiler + GeneCode Calibrator)
  4. Conform to unseen target meshes (both Body and Face!)
  5. Sculpt (Body measurement solve + Face patch Gizmo)
  6. One-Click Regenerate Rig (BindPose + Adaptive Skinning + Adaptive RBF + Calibrated Face RigLogic + Accessory Warp)
  7. Drive facial animations via OpenRigLogic curves + Inverse RigLogic Fitting + Cross-Rig Curve Retargeter
  8. Export self-contained .openrig bundle + standard rigged .glb (with Skeleton + Skinning + Morph Targets!)
"""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import torch

from openhuman.anim_driver import AnimationClip, CurvePlayer, CurveRetargeter, RigFitConfig, RigLogicFitter
from openhuman.conformer import BodyConformConfig, FaceConformConfig
from openhuman.datasets import (
    AnnyBodyAdapter,
    CustomFolderLoader,
    ICTFaceKitAdapter,
    generate_synthetic_body_dataset,
    generate_synthetic_face_dataset,
)
from openhuman.rigger import CharacterEditor, RigRegenerator, export_glb, export_openrig_bundle
from openhuman.trainer import BodyTrainConfig, BodyTrainer, FaceTrainConfig, FaceTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end OpenHumanStudio training, conform & rig pipeline")
    parser.add_argument("--body-source", choices=["synthetic", "anny", "custom"], default="synthetic")
    parser.add_argument("--face-source", choices=["synthetic", "ict-facekit", "custom"], default="synthetic")
    parser.add_argument("--custom-body-dir", type=str, default=None)
    parser.add_argument("--custom-face-dir", type=str, default=None)
    parser.add_argument("--ict-dir", type=str, default="data/ICT-FaceKit")
    parser.add_argument("--out-dir", type=str, default="outputs/demo_run")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"=== OpenHumanStudio Full Pipeline (device={'cuda' if torch.cuda.is_available() else 'cpu'}) ===")

    # 1. Load datasets
    if args.body_source == "anny":
        body_ds = AnnyBodyAdapter.sample_body_dataset(num_identities=24)
    elif args.body_source == "custom" and args.custom_body_dir:
        body_ds = CustomFolderLoader.load_body(args.custom_body_dir)
    else:
        body_ds = generate_synthetic_body_dataset(num_identities=24, include_rom_poses=True)

    if args.face_source == "ict-facekit":
        face_ds = ICTFaceKitAdapter.load_as_face_dataset(args.ict_dir, num_identities=24, max_expressions=16)
    elif args.face_source == "custom" and args.custom_face_dir:
        face_ds = CustomFolderLoader.load_face(args.custom_face_dir)
    else:
        face_ds = generate_synthetic_face_dataset(num_identities=20)

    # 2. Train Body Model
    print("\n[1/6] Training BodyModel (JointEstimator + Shape PCA + Adaptive Skinning + Adaptive RBF)...")
    body_model, b_metrics = BodyTrainer(BodyTrainConfig()).train(body_ds)
    body_model.save(out_root / "models" / "body_model")
    print(
        f"  -> Global modes: {b_metrics.num_global_modes} | Shape RMSE: {b_metrics.shape_recon_rmse_mm:.2f} mm | "
        f"Joint RMSE: {b_metrics.joint_estimator_rmse_mm:.2f} mm | "
        f"Skin PCA modes: {b_metrics.skin_pca_modes} | RBF PCA modes: {b_metrics.rbf_pca_modes} "
        f"(ROM RMSE {b_metrics.rbf_pose_rmse_before_mm:.2f} -> {b_metrics.rbf_pose_rmse_after_mm:.2f} mm)"
    )

    # 3. Train Face Package
    print("\n[2/6] Training FacePackage (PatchBlendModel + Reverse RigLogic Compiler + GeneCode)...")
    face_pkg, f_metrics = FaceTrainer(FaceTrainConfig()).train(face_ds)
    face_pkg.save(out_root / "models" / "face_package")
    print(
        f"  -> Patches: {f_metrics.num_patches} | Neutral RMSE: {f_metrics.neutral_recon_rmse_mm:.2f} mm | "
        f"Reverse-Compiled Expr RMSE: {f_metrics.mean_expression_compile_rmse_mm:.3f} mm | "
        f"Calibrated Expressions: {f_metrics.num_calibrated_expressions}"
    )

    # 4. Conform to unseen held-out target meshes
    print("\n[3/6] Conforming trained models to unseen input body & face meshes...")
    editor = CharacterEditor(body_model=body_model, face_package=face_pkg)
    if args.body_source == "anny":
        unseen_body = AnnyBodyAdapter.sample_body_dataset(num_identities=1, seed=999).samples[0]
    else:
        unseen_body = generate_synthetic_body_dataset(num_identities=1, include_rom_poses=False, seed=999).samples[0]
    b_report = editor.conform_body(
        unseen_body.neutral_vertices,
        target_faces=body_ds.archetype.faces,
        config=BodyConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15),
    )
    print(
        f"  -> Body Conform ICP RMSE: {b_report.initial_rmse_mm:.2f} mm -> "
        f"parametric {b_report.parametric_rmse_mm:.2f} mm -> refined {b_report.final_rmse_mm:.2f} mm"
    )

    unseen_face = generate_synthetic_face_dataset(num_identities=1, seed=999).samples[0]
    f_report = editor.conform_face(
        unseen_face.neutral_vertices,
        target_faces=face_ds.archetype.faces,
        config=FaceConformConfig(),
    )
    print(
        f"  -> Face Conform ICP RMSE: {f_report.initial_rmse_mm:.2f} mm -> "
        f"parametric {f_report.parametric_rmse_mm:.2f} mm -> refined {f_report.final_rmse_mm:.2f} mm"
    )

    # 5. Interactive Sculpting (Measurements + Face Patch Gizmo) & One-Click Rig Regeneration
    print("\n[4/6] Sculpting measurements & face patch gizmo, then Regenerating full Body & Face Rigs...")
    cur_meas = editor.evaluate_body(evaluate_pose=False)["measurements"]
    target_h = cur_meas.get("height", 1.72) + 0.05
    solved_meas = editor.set_body_measurement_targets({"height": target_h}, solve=True)
    print(f"  -> Height target {target_h:.3f}m solved to {solved_meas['height']:.3f}m")
    editor.scale_face_gizmo("nose", 1.12, symmetric=True)
    editor.translate_face_gizmo("eye_l", [0.002, 0.001, 0.0], symmetric=True)

    char = RigRegenerator.regenerate(
        name="custom_conformed_hero",
        body_model=body_model,
        body_state=editor.body_state,
        face_package=face_pkg,
        face_state=editor.face_state,
    )
    bundle_dir = export_openrig_bundle(char, out_root / "exports" / "custom_conformed_hero.openrig")
    body_glb = export_glb(char.body_rig, out_root / "exports" / "custom_body.glb", bake_morph_targets=False)
    face_glb = export_glb(char.face_rig, out_root / "exports" / "custom_face.glb", bake_morph_targets=True)
    print(f"  -> Exported OpenRig bundle: {bundle_dir}")
    print(f"  -> Exported rigged glTF 2.0: {body_glb} & {face_glb}")

    # 6. Animation Driving, Inverse RigLogic Fitting & Cross-Rig Curve Retargeter
    print("\n[5/6] Driving regenerated Face RigLogic with animation curves & testing Inverse RigLogic Fitting...")
    player = CurvePlayer(char.face_rig)
    rom_clip = player.generate_rom_clip(frames_per_control=6)
    anim_out = player.evaluate_clip(rom_clip)
    rom_clip.save(out_root / "exports" / "face_rom_curves.json")

    # Reverse-solve GUI curves purely from animated vertices!
    fitter = RigLogicFitter(char.face_rig, RigFitConfig(steps=100))
    fitted_clip, fit_rmse_mm = fitter.fit_meshes(anim_out["vertices"][:24])
    print(f"  -> Driven {rom_clip.num_frames} frames | Inverse RigLogic Fitting RMSE: {fit_rmse_mm:.3f} mm")

    # Demonstrate Cross-Rig Curve Retargeter (e.g., external ARKit-like curves -> custom GUI curves)
    print("\n[6/6] Training real-time Cross-Rig CurveRetargeter MLP (External Curves -> Custom Face Curves)...")
    n_gui = char.face_rig.schema.num_gui_controls
    # Simulate an external source curve space with shifted/mixed parameterization
    rng = np.random.default_rng(7)
    A_mix = rng.normal(0.0, 0.5, size=(n_gui, n_gui + 3)).astype(np.float32)
    src_names = [f"EXT_ARKit_{i}" for i in range(n_gui + 3)]
    src_samples = rng.uniform(-0.5, 1.0, size=(120, n_gui + 3)).astype(np.float32)
    g_min = char.face_rig.gui_min.detach().cpu().numpy()
    g_max = char.face_rig.gui_max.detach().cpu().numpy()
    tgt_samples = np.clip(src_samples @ A_mix.T, g_min, g_max)

    retargeter = CurveRetargeter(src_names, char.face_rig.schema.gui_control_names, g_min, g_max)
    ret_rmse = retargeter.fit_pairs(src_samples, tgt_samples, epochs=200)
    retargeter.save(out_root / "models" / "curve_retargeter.pt")
    print(f"  -> Cross-Rig CurveRetargeter training RMSE: {ret_rmse:.4f}")
    print("\n=== ALL 6 STAGES COMPLETED SUCCESSFULLY! ===")


if __name__ == "__main__":
    main()
