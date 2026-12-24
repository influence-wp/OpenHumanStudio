"""Train Industrial v2 Real Body (13.7k verts, 163 bones, 19 regions, 256 morphs, ROM RBF + Skinning PCA)
and Real Face (4.5k verts, 64 bones, 16 patches, 52 ARKit/FACS + PSD + Adaptive Face Skinning + GeneCode).

Saves both models under `outputs/industrial_v2/` so they can be loaded directly by `studio_app.server`
or exported as standard rigged glTF 2.0 (.glb) and self-contained .openrig bundles.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import time
import torch

from openhuman.anim_driver import CurvePlayer, RigFitConfig, RigLogicFitter
from openhuman.conformer import BodyConformConfig, FaceConformConfig
from openhuman.datasets import AnnyBodyAdapter, AnnyFaceAdapter, MetachaBodyAdapter
from openhuman.rigger import CharacterEditor, RigRegenerator, export_glb, export_openrig_bundle
from openhuman.trainer import BodyTrainConfig, BodyTrainer, FaceTrainConfig, FaceTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-calibration", action="store_true")
    parser.add_argument("--candidate", type=Path, help="Edited archetype on the same registered samples")
    parser.add_argument("--calibration", type=Path, default=Path("outputs/industrial_v2/calibration"))
    args = parser.parse_args()
    t0 = time.time()
    out_root = Path("outputs/industrial_v2")
    out_root.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== OpenHumanStudio Industrial v2 Real-Human Training (device={dev}) ===")

    # ------------------------------------------------------------------
    # 1. PRODUCTION BODY: metacha
    # ------------------------------------------------------------------
    tb = time.time()
    mhr_dir = Path("data/mhr_assets")
    if (mhr_dir / "lod1.npz").exists():
        print("\n[1/4] Generating 120 metacha training samples from MHR assets...")
        body_ds = MetachaBodyAdapter.sample_body_dataset(
            asset_dir=mhr_dir, lod=1, num_identities=120, include_rom_poses=True, rom_identity_count=16, seed=42, device=dev
        )
    else:
        print("\n[1/4] Sampling 120 diverse real MakeHuman bodies (fallback — MHR assets not found)...")
        body_ds = AnnyBodyAdapter.sample_body_dataset(num_identities=120, include_rom_poses=True, rom_identity_count=16, seed=42)
    print(
        f"  -> {body_ds.num_samples} bodies | V={body_ds.archetype.num_vertices} | F={body_ds.archetype.num_faces} | "
        f"J={body_ds.archetype.skeleton.num_joints} | Regions={len(body_ds.archetype.regions)} | "
        f"SkelProps={len(body_ds.archetype.skeleton_proportions)} | Measurements={len(body_ds.archetype.measurements)}"
    )

    if args.candidate:
        from openhuman.core.specs import ArchetypeSpec
        from openhuman.calibration.checks import fingerprint
        candidate = ArchetypeSpec.load(args.candidate)
        base = body_ds.archetype
        if (candidate.skeleton is None or candidate.skeleton.joint_names != base.skeleton.joint_names
                or fingerprint(base.vertices, base.faces) != fingerprint(candidate.vertices, candidate.faces)):
            raise ValueError("Candidate must match registered topology, rest mesh and joint order")
        body_ds.archetype = candidate

    if args.prepare_calibration or not (args.calibration / "review.json").exists():
        from openhuman.calibration import component
        prepare = component("calibration.workflow").prepare
        report = prepare(body_ds, args.calibration)
        print(f"标定结果 {report['status']}  {args.calibration}，完成视觉复核后再训练。")
        return

    body_model, b_m = BodyTrainer(
        BodyTrainConfig(
            min_global_modes=24,
            # With independent hand modes, 32 global components lose body detail.
            max_global_modes=48 if (mhr_dir / "lod1.npz").exists() else 32,
            max_regional_modes=8,
            variance_ratio=0.9995,
            train_skin_pca=True,
            train_rbf_pca=False,
            device=dev,
        )
    ).train(body_ds, calibration=args.calibration)
    body_model.save(out_root / "models" / "body_model")
    print(
        f"  -> BodyModel v2 trained in {time.time()-tb:.1f}s:\n"
        f"     Global PCA: {b_m.num_global_modes} | Regional PCA: {sum(b_m.regional_mode_counts.values())} "
        f"(Total Shape Dims = {b_m.total_shape_dimensions})\n"
        f"     Semantics: {b_m.num_semantic_controls} | Skinning PCA Modes: {b_m.skin_pca_modes}\n"
        f"     Joint modes: {b_m.total_skeleton_dimensions} {b_m.regional_joint_mode_counts}\n"
        f"     Shape RMSE: {b_m.shape_recon_rmse_mm:.2f} mm | Joint estimator RMSE: {b_m.joint_estimator_rmse_mm:.2f} mm"
    )

    # ------------------------------------------------------------------
    # 2. REAL INDUSTRIAL FACE (4,538 verts, 9,014 tris, 64 facial bones, 16 patches, 52 ARKit FACS + PSD)
    # ------------------------------------------------------------------
    tf = time.time()
    print("\n[2/4] Sampling 48 diverse real MakeHuman heads (11 semantics + 129 facial morphs + 52 ARKit FACS + 4 PSD combos)...")
    face_ds = AnnyFaceAdapter.sample_face_dataset(num_identities=48, expr_identities=14, seed=123)
    print(
        f"  -> {face_ds.num_samples} heads | V={face_ds.archetype.num_vertices} | F={face_ds.archetype.num_faces} | "
        f"J={face_ds.archetype.skeleton.num_joints} | Patches={len(face_ds.archetype.regions)} | "
        f"Raw FACS={face_ds.archetype.rig_schema.num_raw_controls} | PSD={face_ds.archetype.rig_schema.num_psd_controls} | "
        f"WrinkleMaps={len(face_ds.archetype.rig_schema.animated_map_names)}"
    )

    face_pkg, f_m = FaceTrainer(
        FaceTrainConfig(
            max_patch_modes=8,
            max_gene_modes=20,
            compile_base_joint_steps=40,
            compile_per_id_joint_steps=10,
            max_identities_for_full_compile=14,
            train_face_skin_pca=True,
            device=dev,
        )
    ).train(face_ds)
    face_pkg.save(out_root / "models" / "face_package")
    print(
        f"  -> FacePackage v2 trained in {time.time()-tf:.1f}s:\n"
        f"     Patches: {f_m.num_patches} (Total Patch Dims = {f_m.total_patch_dimensions}) | "
        f"Semantics: {f_m.num_semantic_controls} | Face Skinning PCA Modes: {f_m.face_skin_pca_modes}\n"
        f"     Neutral RMSE: {f_m.neutral_recon_rmse_mm:.2f} mm | "
        f"Reverse-Compiled 52-FACS+PSD RMSE: {f_m.mean_expression_compile_rmse_mm:.3f} mm | "
        f"GeneCode Calibrated Expressions: {f_m.num_calibrated_expressions}"
    )

    # ------------------------------------------------------------------
    # 3. CONFORM + SCULPT + REGENERATE RIG VERIFICATION
    # ------------------------------------------------------------------
    print("\n[3/4] Testing Conform, Independent Skeleton Proportions, and Rig Regeneration on unseen real meshes...")
    editor = CharacterEditor(body_model=body_model, face_package=face_pkg)
    unseen_body = AnnyBodyAdapter.sample_body_dataset(num_identities=1, include_rom_poses=False, seed=999).samples[0]
    b_rep = editor.conform_body(
        unseen_body.neutral_vertices,
        target_faces=body_ds.archetype.faces,
        config=BodyConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15, device=dev),
    )
    print(f"  -> Real Body Conform ICP: {b_rep.initial_rmse_mm:.2f} -> param {b_rep.parametric_rmse_mm:.2f} -> refined {b_rep.final_rmse_mm:.2f} mm")

    unseen_face = AnnyFaceAdapter.sample_face_dataset(num_identities=1, expr_identities=0, seed=999).samples[0]
    f_rep = editor.conform_face(
        unseen_face.neutral_vertices,
        target_faces=face_ds.archetype.faces,
        config=FaceConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15, device=dev),
    )
    print(f"  -> Real Face Conform ICP: {f_rep.initial_rmse_mm:.2f} -> param {f_rep.parametric_rmse_mm:.2f} -> refined {f_rep.final_rmse_mm:.2f} mm")

    # Test independent Skeleton Proportion change + Face RigLogic regeneration
    editor.set_body_skeleton_proportions({"thigh_length": 1.06, "shoulder_width": 1.05})
    char = RigRegenerator.regenerate(
        name="industrial_v2_hero",
        body_model=body_model,
        body_state=editor.body_state,
        face_package=face_pkg,
        face_state=editor.face_state,
        use_deformation_transfer=False,
    )
    export_openrig_bundle(char, out_root / "exports" / "industrial_v2_hero.openrig")
    b_glb = export_glb(char.body_rig, out_root / "exports" / "industrial_v2_body.glb", bake_morph_targets=False)
    f_glb = export_glb(char.face_rig, out_root / "exports" / "industrial_v2_face.glb", bake_morph_targets=True, max_morph_targets=52)
    print(f"  -> Exported GLBs: {b_glb} ({b_glb.stat().st_size/1024/1024:.2f} MB) | {f_glb} ({f_glb.stat().st_size/1024/1024:.2f} MB)")

    # ------------------------------------------------------------------
    # 4. 52-FACS CURVE DRIVING & INVERSE RIGLOGIC FITTING VERIFICATION
    # ------------------------------------------------------------------
    print("\n[4/4] Testing 52-ARKit OpenRigLogic Animation Driving & Inverse Curve Solving...")
    player = CurvePlayer(char.face_rig, device=dev)
    clip = player.generate_rom_clip(frames_per_control=2)
    anim = player.evaluate_clip(clip)
    # Test inverse solving on a subset of 12 expressive frames
    fitter = RigLogicFitter(char.face_rig, RigFitConfig(steps=80, device=dev))
    _, fit_rmse = fitter.fit_meshes(anim["vertices"][:12])
    print(f"  -> Driven {clip.num_frames} frames across 52 ARKit curves | Inverse RigLogic Fitting RMSE: {fit_rmse:.3f} mm")
    print(f"\n=== INDUSTRIAL V2 TRAINING & VERIFICATION COMPLETE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
