"""Automated validators enforcing OpenHumanStudio v2 Spec for private datasets and trained model packages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List
import numpy as np

from .specs import ArchetypeSpec

if TYPE_CHECKING:
    from ..datasets.base import BodyDataset, FaceDataset


@dataclass
class ValidationReport:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            msg = "\n".join(f"  - {e}" for e in self.errors)
            raise ValueError(f"OpenHuman v2 Spec Validation FAILED:\n{msg}")


class DatasetValidator:
    """Machine-check private/open datasets against MODEL_SPEC_V2.md before training."""

    @staticmethod
    def validate_archetype(arch: ArchetypeSpec, *, require_skeleton: bool = True) -> ValidationReport:
        errors: List[str] = []
        warnings: List[str] = []

        if arch.vertices.ndim != 2 or arch.vertices.shape[1] != 3:
            errors.append(f"vertices must be (V, 3), got {arch.vertices.shape}")
        if not np.isfinite(arch.vertices).all():
            errors.append("archetype vertices contain NaN or Inf")
        if arch.faces.ndim != 2 or arch.faces.shape[1] != 3:
            errors.append(f"faces must be triangulated (F, 3), got {arch.faces.shape}")
        elif arch.faces.min() < 0 or arch.faces.max() >= arch.num_vertices:
            errors.append("face indices out of vertex bounds")

        if arch.skeleton is None:
            if require_skeleton:
                errors.append("ArchetypeSpec.skeleton is required for industrial v2 rigging")
        else:
            J = arch.skeleton.num_joints
            if len(arch.skeleton.parent_indices) != J:
                errors.append("skeleton parent_indices length mismatch")
            # Detect cycles in skeleton hierarchy
            for j in range(J):
                cur = j
                steps = 0
                while cur >= 0:
                    cur = arch.skeleton.parent_indices[cur]
                    steps += 1
                    if steps > J:
                        errors.append(f"cycle detected in skeleton hierarchy at joint {j}")
                        break

            if arch.default_skin_weights is not None:
                sw = arch.default_skin_weights
                if sw.shape != (arch.num_vertices, J):
                    errors.append(f"default_skin_weights shape {sw.shape} != ({arch.num_vertices}, {J})")
                else:
                    if not np.isfinite(sw).all():
                        errors.append("default_skin_weights contain NaN or Inf")
                    if float(sw.min()) < -1e-5:
                        errors.append(f"negative skinning weight detected: {sw.min()}")
                    row_err = float(np.max(np.abs(sw.sum(axis=1) - 1.0)))
                    if row_err > 1e-2:
                        errors.append(f"skinning weight rows not normalized (max |sum-1| = {row_err:.4f})")

        if not arch.regions:
            warnings.append("No anatomical regions defined — regional sculpting & regional PCA will be limited")

        return ValidationReport(ok=len(errors) == 0, errors=errors, warnings=warnings)

    @classmethod
    def validate_body_dataset(cls, ds: BodyDataset) -> ValidationReport:
        rep = cls.validate_archetype(ds.archetype)
        V = ds.archetype.num_vertices
        J = ds.archetype.skeleton.num_joints if ds.archetype.skeleton else 0
        if ds.num_samples < 2:
            rep.errors.append(f"BodyDataset requires >= 2 samples, got {ds.num_samples}")
        for s in ds.samples:
            if s.neutral_vertices.shape != (V, 3):
                rep.errors.append(f"Sample {s.sample_id} neutral shape {s.neutral_vertices.shape} != ({V}, 3)")
            if not np.isfinite(s.neutral_vertices).all():
                rep.errors.append(f"Sample {s.sample_id} contains NaN/Inf vertices")
            if s.world_joints is not None and s.world_joints.shape != (J, 3):
                rep.errors.append(f"Sample {s.sample_id} world_joints shape {s.world_joints.shape} != ({J}, 3)")
            if s.skin_weights is not None and s.skin_weights.shape != (V, J):
                rep.errors.append(f"Sample {s.sample_id} skin_weights shape {s.skin_weights.shape} != ({V}, {J})")
        rep.ok = len(rep.errors) == 0
        return rep

    @classmethod
    def validate_face_dataset(cls, ds: FaceDataset) -> ValidationReport:
        rep = cls.validate_archetype(ds.archetype)
        V = ds.archetype.num_vertices
        J = ds.archetype.skeleton.num_joints if ds.archetype.skeleton else 0
        if ds.num_samples < 1:
            rep.errors.append(f"FaceDataset requires >= 1 sample, got {ds.num_samples}")
        elif ds.num_samples == 1:
            rep.warnings.append(
                "Single-archetype mode (N=1): Patch PCA disabled; Gizmo sculpting, bone-chain proportions, "
                "Conform, Deformation Transfer, and OpenRigLogic compilation remain fully active."
            )
        for s in ds.samples:
            if s.neutral_vertices.shape != (V, 3):
                rep.errors.append(f"Sample {s.sample_id} neutral shape {s.neutral_vertices.shape} != ({V}, 3)")
            if not np.isfinite(s.neutral_vertices).all():
                rep.errors.append(f"Sample {s.sample_id} contains NaN/Inf vertices")
            if s.world_joints is not None and s.world_joints.shape != (J, 3):
                rep.errors.append(f"Sample {s.sample_id} world_joints shape {s.world_joints.shape} != ({J}, 3)")
            for ename, ev in s.expressions.items():
                if ev.shape != (V, 3):
                    rep.errors.append(f"Sample {s.sample_id} expr '{ename}' shape {ev.shape} != ({V}, 3)")
        rep.ok = len(rep.errors) == 0
        return rep
