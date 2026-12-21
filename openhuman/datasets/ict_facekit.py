"""Open-source USC-ICT/ICT-FaceKit adapter.

ICT-FaceKit (https://github.com/USC-ICT/ICT-FaceKit) is a free, open-source high-resolution
morphable face model built from Light Stage scans with:
- Canonical face mesh topology + eyeballs/teeth/tongue
- 100 identity PCA shape modes
- 53 ARKit/FACS-compatible expression blendshapes

This adapter converts a local clone of ICT-FaceKit into our topology-agnostic
ArchetypeSpec + FaceDataset so you can immediately train PatchBlendModel,
Reverse RigLogic Compiler, and GeneCode on real human facial geometry!
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import json
import subprocess
import numpy as np
import trimesh

from ..core.specs import (
    AnimatedMapRule,
    ArchetypeSpec,
    GuiToRawRule,
    PatchSpec,
    PSDRule,
    RigSchema,
    SkeletonSpec,
)
from .base import FaceDataset, FaceSample


class ICTFaceKitAdapter:
    """Download & convert USC-ICT/ICT-FaceKit into an OpenHumanStudio FaceDataset."""

    REPO_URL = "https://github.com/USC-ICT/ICT-FaceKit.git"

    @classmethod
    def download(cls, target_dir: str | Path) -> Path:
        out = Path(target_dir)
        if (out / "FaceXModel").exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", cls.REPO_URL, str(out)], check=True)
        return out

    @classmethod
    def load_as_face_dataset(
        cls,
        ict_root: str | Path,
        num_identities: int = 40,
        max_expressions: int = 24,
        seed: int = 42,
    ) -> FaceDataset:
        """Build a real multi-identity, multi-expression FaceDataset from ICT-FaceKit FaceXModel."""
        root = Path(ict_root)
        model_dir = root / "FaceXModel"
        if not model_dir.exists():
            raise FileNotFoundError(
                f"ICT-FaceKit FaceXModel not found at {model_dir}. "
                "Run `python scripts/fetch_open_datasets.py --dataset ict-facekit` first."
            )

        generic_path = model_dir / "generic_neutral_mesh.obj"
        mesh = trimesh.load(str(generic_path), process=False, maintain_order=True)
        base_v = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        V = base_v.shape[0]

        # Load identity shape modes & expression blendshapes from FaceXModel folder
        id_files = sorted(model_dir.glob("identity*.obj"))
        expr_files = sorted(
            [p for p in model_dir.glob("*.obj") if not p.name.startswith("identity") and p.name != "generic_neutral_mesh.obj"]
        )
        expr_files = expr_files[:max_expressions]

        id_deltas = []
        for p in id_files:
            m = trimesh.load(str(p), process=False, maintain_order=True)
            v = np.asarray(m.vertices, dtype=np.float32)
            if v.shape == base_v.shape:
                id_deltas.append(v - base_v)

        expr_deltas: Dict[str, np.ndarray] = {}
        for p in expr_files:
            m = trimesh.load(str(p), process=False, maintain_order=True)
            v = np.asarray(m.vertices, dtype=np.float32)
            if v.shape == base_v.shape:
                expr_deltas[p.stem] = v - base_v

        # Auto-construct a facial skeleton from bounding box proportions (head_root + jaw + brows + eyes + mouth)
        vmin, vmax = base_v.min(axis=0), base_v.max(axis=0)
        center = 0.5 * (vmin + vmax)
        ext = vmax - vmin
        joint_names = [
            "head_root", "jaw", "brow_l", "brow_r", "eyelid_l", "eyelid_r",
            "mouth_corner_l", "mouth_corner_r", "lip_upper", "lip_lower",
        ]
        parent_indices = [-1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        world_j = np.array(
            [
                center,
                center + [0.0, -0.22 * ext[1], 0.10 * ext[2]],
                center + [0.18 * ext[0], 0.16 * ext[1], 0.36 * ext[2]],
                center + [-0.18 * ext[0], 0.16 * ext[1], 0.36 * ext[2]],
                center + [0.18 * ext[0], 0.08 * ext[1], 0.38 * ext[2]],
                center + [-0.18 * ext[0], 0.08 * ext[1], 0.38 * ext[2]],
                center + [0.15 * ext[0], -0.20 * ext[1], 0.38 * ext[2]],
                center + [-0.15 * ext[0], -0.20 * ext[1], 0.38 * ext[2]],
                center + [0.0, -0.17 * ext[1], 0.42 * ext[2]],
                center + [0.0, -0.23 * ext[1], 0.40 * ext[2]],
            ],
            dtype=np.float32,
        )
        local_t = np.array(
            [world_j[j] if p < 0 else (world_j[j] - world_j[p]) for j, p in enumerate(parent_indices)],
            dtype=np.float32,
        )
        skeleton = SkeletonSpec(
            joint_names=joint_names,
            parent_indices=parent_indices,
            rest_local_translations=local_t,
            rest_local_rotations_xyz=np.zeros_like(local_t),
            core_joint_indices=list(range(len(joint_names))),
        )

        # Smooth facial skinning weights
        sigma = float(0.14 * np.mean(ext))
        skin_w = np.zeros((V, len(joint_names)), dtype=np.float32)
        skin_w[:, 0] = 0.25
        for j in range(1, len(joint_names)):
            d = np.linalg.norm(base_v - world_j[j], axis=1)
            skin_w[:, j] = 1.5 * np.exp(-((d / sigma) ** 2))
        skin_w /= skin_w.sum(axis=1, keepdims=True) + 1e-8

        # Facial patches
        def make_patch(name: str, c_pt: np.ndarray, rad: float, partner: Optional[str] = None) -> PatchSpec:
            d = np.linalg.norm(base_v - c_pt, axis=1)
            w = np.exp(-((d / rad) ** 2)).astype(np.float32)
            idx = np.where(w > 0.05)[0].astype(np.int32)
            return PatchSpec(name, idx, w[idx], symmetric_partner=partner, gizmo_vertex_index=int(np.argmin(d)))

        rad = float(0.22 * np.mean(ext))
        regions = [
            PatchSpec("cranium", np.arange(V, dtype=np.int32), np.full(V, 0.25, dtype=np.float32)),
            make_patch("eye_l", world_j[4], rad, "eye_r"),
            make_patch("eye_r", world_j[5], rad, "eye_l"),
            make_patch("nose", center + [0.0, 0.0, 0.45 * ext[2]], rad),
            make_patch("mouth", world_j[8], rad),
            make_patch("jaw", world_j[1], rad * 1.2),
        ]

        raw_names = list(expr_deltas.keys())
        gui_to_raw = [GuiToRawRule(i, i, 0.0, 1.0, 1.0, 0.0) for i in range(len(raw_names))]
        rig_schema = RigSchema(
            gui_control_names=[f"CTRL_{n}" for n in raw_names],
            raw_control_names=raw_names,
            gui_to_raw_rules=gui_to_raw,
        )

        archetype = ArchetypeSpec(
            name="ict_facekit_face",
            domain="face",
            up_axis="Y",
            vertices=base_v,
            faces=faces,
            skeleton=skeleton,
            default_skin_weights=skin_w,
            rig_schema=rig_schema,
            regions=regions,
            landmarks={
                "nose_tip": int(np.argmax(base_v[:, 2])),
                "chin": int(np.argmin(base_v[:, 1])),
                "left_eye": int(np.argmin(np.linalg.norm(base_v - world_j[4], axis=1))),
                "right_eye": int(np.argmin(np.linalg.norm(base_v - world_j[5], axis=1))),
                "mouth_center": int(np.argmin(np.linalg.norm(base_v - world_j[8], axis=1))),
            },
        )

        # Sample realistic identities + identity-scaled expressions
        rng = np.random.default_rng(seed)
        id_stack = np.stack(id_deltas, axis=0) if id_deltas else np.zeros((1, V, 3), dtype=np.float32)
        K_id = id_stack.shape[0]

        samples: List[FaceSample] = []
        for i in range(num_identities):
            coeffs = rng.normal(0.0, 0.45 / np.sqrt(max(K_id, 1)), size=(K_id,)).astype(np.float32)
            v_i = base_v + np.tensordot(coeffs, id_stack, axes=(0, 0))
            # Scale joints smoothly via nearest-vertex offsets from neutral
            j_i = world_j.copy()
            for j in range(len(joint_names)):
                nn_v = int(np.argmin(np.linalg.norm(base_v - world_j[j], axis=1)))
                j_i[j] = world_j[j] + (v_i[nn_v] - base_v[nn_v])
            scale_ratio = float(np.linalg.norm(v_i.std(axis=0)) / (np.linalg.norm(base_v.std(axis=0)) + 1e-6))
            exprs = {ename: (v_i + edelta * scale_ratio).astype(np.float32) for ename, edelta in expr_deltas.items()}
            samples.append(
                FaceSample(
                    sample_id=f"ict_{i:03d}",
                    neutral_vertices=v_i.astype(np.float32),
                    world_joints=j_i.astype(np.float32),
                    expressions=exprs,
                    skin_weights=skin_w.copy(),
                )
            )

        return FaceDataset(archetype=archetype, samples=samples)
