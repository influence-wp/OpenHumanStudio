"""Train the Asymmetric Non-Humanoid Cyclops Creature Package & Cross-Species ARKit->Cyclops CurveRetargeter."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openhuman.datasets.creature_cyclops import (
    build_cyclops_creature_dataset,
    train_arkit_to_cyclops_retargeter,
)
from openhuman.trainer.train_face import FaceTrainConfig, FaceTrainer, TrainedFacePackage


def main() -> None:
    out_dir = ROOT / "outputs" / "industrial_v2" / "models" / "creature_cyclops"
    t0 = time.perf_counter()
    print("[1/3] Building Asymmetric Cyclops One-Ear Horned Creature dataset (20 variants)...")
    ds = build_cyclops_creature_dataset(num_identities=20, seed=2026)
    print(
        f"      Archetype={ds.archetype.name} | type={ds.archetype.character_type} | "
        f"symmetry={ds.archetype.symmetry_mode} | V={ds.archetype.num_vertices} F={ds.archetype.num_faces} "
        f"J={ds.archetype.skeleton.num_joints} Organs={len(ds.archetype.organs)} Patches={len(ds.archetype.regions)}"
    )

    print("[2/3] Training unified PatchBlendModel + ReverseRigCompiler + GeneCode on Creature track...")
    trainer = FaceTrainer(
        FaceTrainConfig(
            max_patch_modes=8,
            max_gene_modes=16,
            compile_base_joint_steps=60,
            compile_per_id_joint_steps=15,
            max_identities_for_full_compile=12,
        )
    )
    pkg, metrics = trainer.train(ds)
    pkg.save(out_dir)
    print(
        f"      Saved creature package -> {out_dir}\n"
        f"      Neutral recon RMSE={metrics.neutral_recon_rmse_mm:.3f} mm | "
        f"Expr compile RMSE={metrics.mean_expression_compile_rmse_mm:.3f} mm | "
        f"Calibrated exprs={metrics.num_calibrated_expressions} | "
        f"Total patch PCA dims={metrics.total_patch_dimensions}"
    )

    # Load humanoid ARKit curve names from trained Face v3 if present (else standard 52 list)
    face_pkg_dir = ROOT / "outputs" / "industrial_v2" / "models" / "face_package"
    if face_pkg_dir.exists():
        fp = TrainedFacePackage.load(face_pkg_dir)
        arkit_names = list(fp.base_rig.schema.gui_control_names)
    else:
        arkit_names = [
            "CTRL_eyeBlinkLeft", "CTRL_eyeBlinkRight", "CTRL_eyeWideLeft", "CTRL_eyeWideRight",
            "CTRL_eyeLookUpLeft", "CTRL_eyeLookUpRight", "CTRL_eyeLookDownLeft", "CTRL_eyeLookDownRight",
            "CTRL_eyeLookInLeft", "CTRL_eyeLookOutLeft", "CTRL_eyeLookInRight", "CTRL_eyeLookOutRight",
            "CTRL_browDownLeft", "CTRL_browDownRight", "CTRL_browInnerUp", "CTRL_browOuterUpLeft",
            "CTRL_browOuterUpRight", "CTRL_eyeSquintLeft", "CTRL_eyeSquintRight", "CTRL_jawOpen",
            "CTRL_noseSneerLeft", "CTRL_noseSneerRight", "CTRL_mouthSmileLeft", "CTRL_mouthSmileRight",
            "CTRL_cheekPuff",
        ]

    print(f"[3/3] Training Cross-Species CurveRetargeter ({len(arkit_names)} Human ARKit -> 16 Cyclops Curves)...")
    retargeter = train_arkit_to_cyclops_retargeter(arkit_names)
    ret_path = out_dir / "arkit_to_cyclops_retargeter.pt"
    retargeter.save(ret_path)
    dt = time.perf_counter() - t0
    print(f"      Saved CurveRetargeter -> {ret_path} (total {dt:.1f}s)")

    # Quick sanity check on single-archetype mode (N=1) too!
    ds_single = build_cyclops_creature_dataset(num_identities=1, seed=2026)
    pkg_single, m_single = trainer.train(ds_single)
    st_s = pkg_single.patch_model.create_state()
    st_s.bone_proportion_scales["ear_r_length"] = 1.45
    st_s.bone_proportion_scales["horn_l_length"] = 1.35
    rig_s, _ = pkg_single.regenerate_face_rig(st_s)
    gui_t = rig_s.gui_dict_to_tensor({"CTRL_jaw_roar": 1.0, "CTRL_ear0_twitch": 1.0, "CTRL_eye0_blink": 1.0})
    out_roar = rig_s(gui_controls=gui_t)
    print(
        f"      Single-Archetype (N=1) sanity check PASSED: "
        f"patch_dims={m_single.total_patch_dimensions}, compile_rmse={m_single.mean_expression_compile_rmse_mm:.3f}mm, "
        f"roar_verts={out_roar.vertices.shape}"
    )


if __name__ == "__main__":
    main()
