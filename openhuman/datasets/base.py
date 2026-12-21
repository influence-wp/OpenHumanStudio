"""Unified dataset protocol for both open-source benchmarks and private custom datasets.

To train on your own custom topology & skeleton:
1. Prepare an ArchetypeSpec directory (archetype_meta.json + archetype_geo.npz).
2. Store your aligned character meshes in a folder with manifest.json (see CustomFolderLoader).
3. Pass the loaded BodyDataset / FaceDataset directly to BodyTrainer / FaceTrainer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import trimesh

from ..core.specs import ArchetypeSpec


@dataclass
class BodySample:
    """Single identity sample for Body training (MODEL_SPEC_V2)."""

    sample_id: str
    neutral_vertices: np.ndarray  # (V, 3) float32 in canonical A-pose
    world_joints: Optional[np.ndarray] = None  # (J, 3) float32
    skin_weights: Optional[np.ndarray] = None  # (V, J) float32 optional GT
    semantic_attributes: Dict[str, float] = field(default_factory=dict)  # e.g. gender, age, weight, muscle, height
    # Optional multi-pose ROM frames: list of (delta_local_rotations_xyz (J, 3), posed_vertices (V, 3))
    pose_frames: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


@dataclass
class BodyDataset:
    """Topology-agnostic body training dataset."""

    archetype: ArchetypeSpec
    samples: List[BodySample]

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    def neutral_vertices_array(self) -> np.ndarray:
        return np.stack([s.neutral_vertices for s in self.samples], axis=0).astype(np.float32)

    def world_joints_array(self) -> Optional[np.ndarray]:
        if all(s.world_joints is not None for s in self.samples):
            return np.stack([s.world_joints for s in self.samples], axis=0).astype(np.float32)
        return None


@dataclass
class FaceSample:
    """Single identity sample for Face training (MODEL_SPEC_V2)."""

    sample_id: str
    neutral_vertices: np.ndarray  # (V, 3) float32
    world_joints: Optional[np.ndarray] = None  # (J, 3) float32
    expressions: Dict[str, np.ndarray] = field(default_factory=dict)  # expr_name -> (V, 3) float32
    skin_weights: Optional[np.ndarray] = None  # (V, J) float32 optional GT
    semantic_attributes: Dict[str, float] = field(default_factory=dict)


@dataclass
class FaceDataset:
    """Topology-agnostic face & expression training dataset."""

    archetype: ArchetypeSpec
    samples: List[FaceSample]

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    def neutral_vertices_array(self) -> np.ndarray:
        return np.stack([s.neutral_vertices for s in self.samples], axis=0).astype(np.float32)


def _load_mesh_vertices(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    mesh = trimesh.load(str(path), process=False, maintain_order=True)
    return np.asarray(mesh.vertices, dtype=np.float32)


class CustomFolderLoader:
    """Drop-in loader for private custom Body/Face datasets on disk.

    Expected folder layout:
        dataset_dir/
          archetype/               # saved ArchetypeSpec
          manifest.json            # list of sample records:
            {
              "domain": "body" | "face",
              "samples": [
                {
                  "id": "char_001",
                  "neutral": "meshes/char_001.obj",      # or .npy / .ply / .glb
                  "joints": "joints/char_001.npy",       # optional (J, 3)
                  "skin_weights": "skin/char_001.npy",   # optional (V, J)
                  "poses": [                             # optional for body
                    {"rotations": "poses/char_001_p0_rot.npy", "mesh": "poses/char_001_p0.obj"}
                  ],
                  "expressions": {                       # optional for face
                    "jawOpen": "expr/char_001_jawOpen.obj",
                    "jawOpen__mouthSmileL": "expr/char_001_combo.obj"
                  }
                }
              ]
            }
    """

    @staticmethod
    def load_body(dataset_dir: str | Path) -> BodyDataset:
        root = Path(dataset_dir)
        archetype = ArchetypeSpec.load(root / "archetype")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        samples: List[BodySample] = []
        for rec in manifest["samples"]:
            nv = _load_mesh_vertices(root / rec["neutral"])
            if nv.shape[0] != archetype.num_vertices:
                raise ValueError(
                    f"Sample {rec['id']} vertex count {nv.shape[0]} != archetype {archetype.num_vertices}. "
                    "Run conformer/registration first to align topology."
                )
            wj = np.load(root / rec["joints"]).astype(np.float32) if rec.get("joints") else None
            sw = np.load(root / rec["skin_weights"]).astype(np.float32) if rec.get("skin_weights") else None
            pose_frames = []
            for p in rec.get("poses", []):
                rot = np.load(root / p["rotations"]).astype(np.float32)
                pv = _load_mesh_vertices(root / p["mesh"])
                pose_frames.append((rot, pv))
            samples.append(
                BodySample(
                    sample_id=rec["id"],
                    neutral_vertices=nv,
                    world_joints=wj,
                    skin_weights=sw,
                    semantic_attributes={k: float(v) for k, v in rec.get("semantic_attributes", {}).items()},
                    pose_frames=pose_frames,
                )
            )
        return BodyDataset(archetype=archetype, samples=samples)

    @staticmethod
    def load_face(dataset_dir: str | Path) -> FaceDataset:
        root = Path(dataset_dir)
        archetype = ArchetypeSpec.load(root / "archetype")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        samples: List[FaceSample] = []
        for rec in manifest["samples"]:
            nv = _load_mesh_vertices(root / rec["neutral"])
            if nv.shape[0] != archetype.num_vertices:
                raise ValueError(
                    f"Sample {rec['id']} vertex count {nv.shape[0]} != archetype {archetype.num_vertices}."
                )
            wj = np.load(root / rec["joints"]).astype(np.float32) if rec.get("joints") else None
            sw = np.load(root / rec["skin_weights"]).astype(np.float32) if rec.get("skin_weights") else None
            exprs = {ename: _load_mesh_vertices(root / epath) for ename, epath in rec.get("expressions", {}).items()}
            samples.append(
                FaceSample(
                    sample_id=rec["id"],
                    neutral_vertices=nv,
                    world_joints=wj,
                    expressions=exprs,
                    skin_weights=sw,
                    semantic_attributes={k: float(v) for k, v in rec.get("semantic_attributes", {}).items()},
                )
            )
        return FaceDataset(archetype=archetype, samples=samples)

    @staticmethod
    def save_body(dataset: BodyDataset, dataset_dir: str | Path) -> Path:
        root = Path(dataset_dir)
        (root / "meshes").mkdir(parents=True, exist_ok=True)
        (root / "joints").mkdir(parents=True, exist_ok=True)
        (root / "skin").mkdir(parents=True, exist_ok=True)
        (root / "poses").mkdir(parents=True, exist_ok=True)
        dataset.archetype.save(root / "archetype")
        records = []
        for s in dataset.samples:
            rec: Dict[str, object] = {"id": s.sample_id, "neutral": f"meshes/{s.sample_id}.npy"}
            if s.semantic_attributes:
                rec["semantic_attributes"] = {k: float(v) for k, v in s.semantic_attributes.items()}
            np.save(root / rec["neutral"], s.neutral_vertices)
            if s.world_joints is not None:
                rec["joints"] = f"joints/{s.sample_id}.npy"
                np.save(root / rec["joints"], s.world_joints)
            if s.skin_weights is not None:
                rec["skin_weights"] = f"skin/{s.sample_id}.npy"
                np.save(root / rec["skin_weights"], s.skin_weights)
            if s.pose_frames:
                rec["poses"] = []
                for pi, (rot, pv) in enumerate(s.pose_frames):
                    rpath = f"poses/{s.sample_id}_p{pi}_rot.npy"
                    mpath = f"poses/{s.sample_id}_p{pi}_v.npy"
                    np.save(root / rpath, rot)
                    np.save(root / mpath, pv)
                    rec["poses"].append({"rotations": rpath, "mesh": mpath})
            records.append(rec)
        (root / "manifest.json").write_text(
            json.dumps({"domain": "body", "samples": records}, indent=2), encoding="utf-8"
        )
        return root

    @staticmethod
    def save_face(dataset: FaceDataset, dataset_dir: str | Path) -> Path:
        root = Path(dataset_dir)
        (root / "meshes").mkdir(parents=True, exist_ok=True)
        (root / "joints").mkdir(parents=True, exist_ok=True)
        (root / "skin").mkdir(parents=True, exist_ok=True)
        (root / "expr").mkdir(parents=True, exist_ok=True)
        dataset.archetype.save(root / "archetype")
        records = []
        for s in dataset.samples:
            rec: Dict[str, object] = {"id": s.sample_id, "neutral": f"meshes/{s.sample_id}.npy", "expressions": {}}
            if s.semantic_attributes:
                rec["semantic_attributes"] = {k: float(v) for k, v in s.semantic_attributes.items()}
            np.save(root / rec["neutral"], s.neutral_vertices)
            if s.world_joints is not None:
                rec["joints"] = f"joints/{s.sample_id}.npy"
                np.save(root / rec["joints"], s.world_joints)
            if s.skin_weights is not None:
                rec["skin_weights"] = f"skin/{s.sample_id}.npy"
                np.save(root / rec["skin_weights"], s.skin_weights)
            for ename, ev in s.expressions.items():
                epath = f"expr/{s.sample_id}_{ename}.npy"
                np.save(root / epath, ev)
                rec["expressions"][ename] = epath
            records.append(rec)
        (root / "manifest.json").write_text(
            json.dumps({"domain": "face", "samples": records}, indent=2), encoding="utf-8"
        )
        return root
