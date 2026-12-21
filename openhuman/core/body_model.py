"""Industrial-Grade Parametric BodyModel v3.0 — 1:1 Aligned with UE 5.9 MetaHuman BodyShapeEditor.

Architecture mirrors `MetaHumanCoreTechLib/bodyshapeeditor/src/BodyShapeEditor.cpp` (L4705-4920):
1. Bottom-Up Hierarchical PCA:
   - Raw Controls are strictly LOCAL:
       * `local_joint_<region>_0`      -> Bone-length proportion mode (`localSkeletonIndices`, BodyAttribute::Skeleton)
       * `local_joint_<region>_1..Kj`  -> Regional skeleton joint placement PCA (drives `JointMatrix`)
       * `local_<region>_0..Ks`        -> Skeleton-factorized soft-tissue surface PCA (drives `BlendshapeMatrix`)
   - GUI Controls add Second-Level Global PCA (`global_0..G`) mapped to ALL local raw controls via:
       `raw = gui_to_raw_global @ global + [local_joint; local_shape]`
   - Exact Pseudoinverse Projection (`rawToGlobalGuiControlsSolveMatrix`):
       `global_hat = (A^T A + eps I)^-1 A^T @ raw`
2. Coupled Skeleton-Surface Evaluation (`EvaluateBodyGeometry`):
   - `t_bind = mean_t + JointMatrix @ raw_joint` -> `T_bind = FK(t_bind, rest_r)`
   - `V_soft = mean_v + BlendshapeMatrix @ raw_shape + vertex_deltas`
   - `V_neutral = LBS(V_soft, W_base, T_bind, T_bind_mean^-1)` (feet grounded at Y=0)
   - Supports independent `BodyAttribute` ("both" / "skeleton" / "shape") editing and blending!
3. Adaptive Skinning & RBF Corrective Matrices (`SparseMatrixPCA`):
   - Driven strictly by `global_hat` (projected from total raw controls), matching MetaHuman 1:1!
4. JointEstimator (`V * M_jv * M_jj`) + Shortest-Arc `fix_joint_orients` + Extensible `MeasurementContourSpec` solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import scipy.linalg
import torch
import torch.nn as nn

from .body_extensions import BodySculptExtensions, apply_body_sculpt_extensions
from .joint_estimator import JointEstimator
from .rig_logic import OpenRigLogic
from .semantic_map import SemanticRegressor
from .skinning import (
    compute_bind_matrices,
    euler_xyz_to_matrix,
    fix_joint_orients,
    forward_kinematics,
    inverse_lbs,
    lbs,
    matrix_to_quaternion,
    RBFLogicLayer,
    TwistSwingLayer,
)
from .sparse_pca import SparseMatrixPCA
from .specs import ArchetypeSpec, MeasurementContourSpec, RBFSolverSpec


def _eval_contour_points_torch(vertices: torch.Tensor, spec: MeasurementContourSpec) -> Optional[torch.Tensor]:
    """Evaluate exact barycentric edge_samples if present, else fallback to vertex_indices."""
    if spec.triangle_samples:
        ids, weights = zip(*spec.triangle_samples)
        w = vertices.new_tensor(weights)
        return (vertices[..., list(ids), :] * w[..., None]).sum(dim=-2)
    if spec.edge_samples:
        va = [s[0] for s in spec.edge_samples]
        vb = [s[1] for s in spec.edge_samples]
        alpha = torch.tensor([s[2] for s in spec.edge_samples], dtype=vertices.dtype, device=vertices.device).unsqueeze(-1)
        return alpha * vertices[..., va, :] + (1.0 - alpha) * vertices[..., vb, :]
    if spec.vertex_indices:
        return vertices[..., spec.vertex_indices, :]
    return None


def _eval_contour_points_np(
    vertices: np.ndarray,
    spec: MeasurementContourSpec,
    v_map: Optional[Dict[int, int]] = None,
) -> Optional[np.ndarray]:
    """Fast NumPy barycentric edge_samples / vertex_indices point evaluator."""
    if spec.triangle_samples:
        ids, weights = zip(*spec.triangle_samples)
        if v_map is not None:
            ids = [[v_map[i] for i in face] for face in ids]
        return np.einsum("ij,ijc->ic", np.asarray(weights, dtype=vertices.dtype), vertices[list(ids)])
    if spec.edge_samples:
        if v_map is not None:
            va = [v_map[s[0]] for s in spec.edge_samples]
            vb = [v_map[s[1]] for s in spec.edge_samples]
        else:
            va = [s[0] for s in spec.edge_samples]
            vb = [s[1] for s in spec.edge_samples]
        alpha = np.asarray([s[2] for s in spec.edge_samples], dtype=vertices.dtype)[:, None]
        return alpha * vertices[va] + (1.0 - alpha) * vertices[vb]
    if spec.vertex_indices:
        idx = [v_map[vi] for vi in spec.vertex_indices] if v_map is not None else spec.vertex_indices
        return vertices[idx]
    return None


def compute_measurement(
    vertices: torch.Tensor,
    spec: MeasurementContourSpec,
    raw_controls: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable extensible anthropometric measurement (1:1 aligned with UE 5.9 BodyMeasurement)."""
    kind = spec.kind.lower()
    if kind in ("height", "axis"):
        ax = spec.axis
        if len(spec.vertex_indices) >= 2:
            v_lo, v_hi = spec.vertex_indices[0], spec.vertex_indices[1]
            return vertices[..., v_hi, ax] - vertices[..., v_lo, ax]
        return vertices[..., :, ax].max(dim=-1).values - vertices[..., :, ax].min(dim=-1).values
    if kind in ("distance", "indexed_line", "sampled_line"):
        pts = _eval_contour_points_torch(vertices, spec)
        if pts is None or pts.shape[-2] < 2:
            return torch.zeros(vertices.shape[:-2], dtype=vertices.dtype, device=vertices.device)
        seg = torch.linalg.norm(pts[..., 1:, :] - pts[..., :-1, :], dim=-1)
        return seg.sum(dim=-1)
    if kind == "circumference":
        pts = _eval_contour_points_torch(vertices, spec)
        if pts is None or pts.shape[-2] < 3:
            return torch.zeros(vertices.shape[:-2], dtype=vertices.dtype, device=vertices.device)
        nxt = torch.roll(pts, shifts=-1, dims=-2)
        seg = torch.linalg.norm(nxt - pts, dim=-1)
        return seg.sum(dim=-1)
    if kind == "semantic":
        if raw_controls is None or not spec.semantic_weights:
            return torch.tensor(float(spec.semantic_bias), dtype=vertices.dtype, device=vertices.device)
        w = torch.tensor(spec.semantic_weights, dtype=vertices.dtype, device=vertices.device)
        n = min(w.numel(), raw_controls.shape[-1])
        return float(spec.semantic_bias) + torch.sum(raw_controls[..., :n] * w[:n], dim=-1)
    raise ValueError(f"Unknown measurement kind: {spec.kind}")


def compute_measurement_np(
    vertices: np.ndarray,
    spec: MeasurementContourSpec,
    raw_controls: Optional[np.ndarray] = None,
) -> float:
    """Fast NumPy evaluation for all 5 UE 5.9 BodyMeasurement kinds."""
    kind = spec.kind.lower()
    if kind in ("height", "axis"):
        ax = spec.axis
        if len(spec.vertex_indices) >= 2:
            v_lo, v_hi = spec.vertex_indices[0], spec.vertex_indices[1]
            return float(vertices[v_hi, ax] - vertices[v_lo, ax])
        return float(vertices[:, ax].max() - vertices[:, ax].min())
    if kind in ("distance", "indexed_line", "sampled_line"):
        pts = _eval_contour_points_np(vertices, spec)
        if pts is None or len(pts) < 2:
            return 0.0
        return float(np.linalg.norm(pts[1:] - pts[:-1], axis=1).sum())
    if kind == "circumference":
        pts = _eval_contour_points_np(vertices, spec)
        if pts is None or len(pts) < 3:
            return 0.0
        nxt = np.roll(pts, -1, axis=0)
        return float(np.linalg.norm(nxt - pts, axis=1).sum())
    if kind == "semantic":
        if raw_controls is None or not spec.semantic_weights:
            return float(spec.semantic_bias)
        w = np.asarray(spec.semantic_weights, dtype=np.float32)
        n = min(w.size, raw_controls.size)
        return float(spec.semantic_bias + float(np.dot(raw_controls[:n], w[:n])))
    raise ValueError(f"Unknown measurement kind: {spec.kind}")


@dataclass
class BodyState:
    """Complete editable character state for MetaHuman-aligned BodyModel v3."""

    global_coeffs: np.ndarray  # (K_global,) — GUI global_0..G
    regional_coeffs: Dict[str, np.ndarray] = field(default_factory=dict)  # region -> local_<region>_* (soft tissue)
    regional_joint_coeffs: Dict[str, np.ndarray] = field(default_factory=dict)  # region -> local_joint_<region>_* (skeleton PCA!)
    body_attribute: str = "both"  # "both" | "skeleton" | "shape" (mirrors MetaHuman BodyAttribute)
    semantic_values: Dict[str, float] = field(default_factory=dict)  # optional dataset semantic projection
    skeleton_proportion_scales: Dict[str, float] = field(default_factory=dict)  # legacy/optional explicit bone multiplier
    skin_mode_deltas: Optional[np.ndarray] = None  # diagnostic skinning PCA offsets
    rbf_scale: float = 1.0  # runtime RBF corrective gain (0=off, 1=full)
    enable_twist_swing: bool = True
    uniform_scale: float = 1.0
    vertex_deltas: Optional[np.ndarray] = None  # (V, 3) non-parametric sculpted/conformed detail
    vertex_delta_scale: float = 1.0
    measurement_targets: Dict[str, float] = field(default_factory=dict)
    pose_rotations_xyz: Optional[np.ndarray] = None  # (J, 3) radians for runtime animation pose test
    # UE 5.9 PoseLogic controls: pose_rigid_* (6 DOF) + pose_driver_* conformed custom stance (kept without forced Unpose!)
    pose_rigid_translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    pose_rigid_pelvis_rot: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    conformed_pose_rotations_xyz: Optional[np.ndarray] = None  # (J, 3) custom conformed neutral stance
    pose_blend: float = 0.0  # 0.0 = keep conformed custom stance (default!), 1.0 = blend toward canonical A-pose
    symmetric: bool = True
    fat_mode: str = "creator"  # "stable" (Humanoit: keeps Height/skeleton stable on Fat edit) | "creator" (UE default)
    sculpt_ext: BodySculptExtensions = field(default_factory=BodySculptExtensions)

    def clone(self) -> "BodyState":
        return BodyState(
            global_coeffs=self.global_coeffs.copy(),
            regional_coeffs={k: v.copy() for k, v in self.regional_coeffs.items()},
            regional_joint_coeffs={k: v.copy() for k, v in self.regional_joint_coeffs.items()},
            body_attribute=str(self.body_attribute),
            semantic_values=dict(self.semantic_values),
            skeleton_proportion_scales=dict(self.skeleton_proportion_scales),
            skin_mode_deltas=None if self.skin_mode_deltas is None else self.skin_mode_deltas.copy(),
            rbf_scale=float(self.rbf_scale),
            enable_twist_swing=bool(self.enable_twist_swing),
            uniform_scale=float(self.uniform_scale),
            vertex_deltas=None if self.vertex_deltas is None else self.vertex_deltas.copy(),
            vertex_delta_scale=float(self.vertex_delta_scale),
            measurement_targets=dict(self.measurement_targets),
            pose_rotations_xyz=None if self.pose_rotations_xyz is None else self.pose_rotations_xyz.copy(),
            pose_rigid_translation=self.pose_rigid_translation.copy(),
            pose_rigid_pelvis_rot=self.pose_rigid_pelvis_rot.copy(),
            conformed_pose_rotations_xyz=None if self.conformed_pose_rotations_xyz is None else self.conformed_pose_rotations_xyz.copy(),
            pose_blend=float(self.pose_blend),
            symmetric=bool(self.symmetric),
            fat_mode=str(self.fat_mode),
            sculpt_ext=self.sculpt_ext.clone(),
        )


class BodyModel(nn.Module):
    """MetaHuman-aligned topology- & skeleton-agnostic Hierarchical BodyModel (v3.0, backward-compatible with v2.0)."""

    def __init__(
        self,
        archetype: ArchetypeSpec,
        mean_vertices: np.ndarray,  # (V, 3)
        global_vertex_basis: np.ndarray,  # (V * 3, K_g) linearized effective global vertex modes
        regional_vertex_bases: Dict[str, np.ndarray],  # region_name -> (V * 3, K_r)
        joint_estimator: JointEstimator,
        skin_pca: Optional[SparseMatrixPCA] = None,
        rbf_pca: Optional[SparseMatrixPCA] = None,
        semantic_map: Optional[SemanticRegressor] = None,
        global_stds: Optional[np.ndarray] = None,
        regional_stds: Optional[Dict[str, np.ndarray]] = None,
        # ---- v3.0 MetaHuman Bottom-Up Hierarchical PCA structures ----
        mean_local_translations: Optional[np.ndarray] = None,  # (J, 3)
        regional_joint_bases: Optional[Dict[str, np.ndarray]] = None,  # region -> (J * 3, K_jr)
        regional_joint_stds: Optional[Dict[str, np.ndarray]] = None,
        region_to_joints: Optional[Dict[str, List[int]]] = None,
        gui_to_raw_global: Optional[np.ndarray] = None,  # (N_raw, K_g)
        raw_to_global_solve: Optional[np.ndarray] = None,  # (K_g, N_raw)
        raw_control_names: Optional[List[str]] = None,
        gui_control_names: Optional[List[str]] = None,
    ):
        super().__init__()
        assert archetype.skeleton is not None, "BodyModel requires an ArchetypeSpec with SkeletonSpec"
        self.archetype = archetype
        self.joint_estimator = joint_estimator
        self.skin_pca = skin_pca
        self.rbf_pca = rbf_pca
        self.semantic_map = semantic_map
        self.region_names = list(regional_vertex_bases.keys())

        V = mean_vertices.shape[0]
        J = archetype.skeleton.num_joints

        self.register_buffer("mean_vertices", torch.tensor(mean_vertices, dtype=torch.float32))
        self.register_buffer("global_basis", torch.tensor(global_vertex_basis, dtype=torch.float32))
        self.num_global_modes = int(global_vertex_basis.shape[1])

        self.global_stds = (
            np.ones(self.num_global_modes, dtype=np.float32)
            if global_stds is None
            else global_stds.astype(np.float32)
        )
        self.regional_stds: Dict[str, np.ndarray] = {}
        self.regional_mode_counts: Dict[str, int] = {}
        for idx, rname in enumerate(self.region_names):
            mat = regional_vertex_bases[rname].astype(np.float32)
            self.register_buffer(f"region_basis_{idx}", torch.tensor(mat, dtype=torch.float32))
            self.regional_mode_counts[rname] = int(mat.shape[1])
            if regional_stds and rname in regional_stds:
                self.regional_stds[rname] = regional_stds[rname].astype(np.float32)
            else:
                self.regional_stds[rname] = np.ones(mat.shape[1], dtype=np.float32)

        # ---- Hierarchical MetaHuman v3 buffers ----
        self.hierarchical_mode = (
            mean_local_translations is not None
            and regional_joint_bases is not None
            and gui_to_raw_global is not None
            and raw_to_global_solve is not None
        )
        self.region_to_joints: Dict[str, List[int]] = dict(region_to_joints or {})
        self.regional_joint_mode_counts: Dict[str, int] = {}
        self.regional_joint_stds: Dict[str, np.ndarray] = {}
        self.skeleton_pca_controls: Dict[str, List[int]] = {}
        self.shape_pca_controls: Dict[str, List[int]] = {}
        self.local_skeleton_indices: List[int] = []
        self.local_joint_indices: List[int] = []     # all local_joint_<r>_*
        self.local_shape_indices: List[int] = []     # all local_<r>_*

        if self.hierarchical_mode:
            assert mean_local_translations is not None and regional_joint_bases is not None
            assert gui_to_raw_global is not None and raw_to_global_solve is not None
            mean_lt = mean_local_translations.astype(np.float32)
            self.register_buffer("mean_local_translations", torch.tensor(mean_lt, dtype=torch.float32))
            rest_r = archetype.skeleton.rest_local_rotations_xyz.astype(np.float32)
            self.register_buffer("rest_local_rotations", torch.tensor(rest_r, dtype=torch.float32))
            base_sw = (
                archetype.default_skin_weights.astype(np.float32)
                if archetype.default_skin_weights is not None
                else np.ones((V, J), dtype=np.float32) / max(J, 1)
            )
            self.register_buffer("base_skin_weights", torch.tensor(base_sw, dtype=torch.float32))
            _, inv_bind_mean = compute_bind_matrices(
                torch.tensor(mean_lt, dtype=torch.float32),
                torch.tensor(rest_r, dtype=torch.float32),
                archetype.skeleton.parent_indices,
            )
            self.register_buffer("inv_bind_mean", inv_bind_mean)

            # Assemble JointMatrix (3J, N_raw_joint) and BlendshapeMatrix (3V, N_raw_shape)
            j_cols: List[np.ndarray] = []
            s_cols: List[np.ndarray] = []
            inferred_raw_names: List[str] = []
            raw_cursor = 0
            for rname in self.region_names:
                jb = regional_joint_bases.get(rname, np.zeros((J * 3, 0), dtype=np.float32)).astype(np.float32)
                kj = int(jb.shape[1])
                self.regional_joint_mode_counts[rname] = kj
                if regional_joint_stds and rname in regional_joint_stds:
                    self.regional_joint_stds[rname] = regional_joint_stds[rname].astype(np.float32)
                else:
                    self.regional_joint_stds[rname] = np.ones(kj, dtype=np.float32)
                if kj > 0:
                    j_cols.append(jb)
                    idxs = list(range(raw_cursor, raw_cursor + kj))
                    self.skeleton_pca_controls[rname] = idxs
                    self.local_skeleton_indices.append(idxs[0])
                    self.local_joint_indices.extend(idxs)
                    for k in range(kj):
                        inferred_raw_names.append(f"local_joint_{rname}_{k}")
                    raw_cursor += kj
                else:
                    self.skeleton_pca_controls[rname] = []

            self.num_raw_joint_controls = raw_cursor
            for rname in self.region_names:
                sb = regional_vertex_bases[rname].astype(np.float32)
                ks = int(sb.shape[1])
                if ks > 0:
                    s_cols.append(sb)
                    idxs = list(range(raw_cursor, raw_cursor + ks))
                    self.shape_pca_controls[rname] = idxs
                    self.local_shape_indices.extend(idxs)
                    for k in range(ks):
                        inferred_raw_names.append(f"local_{rname}_{k}")
                    raw_cursor += ks
                else:
                    self.shape_pca_controls[rname] = []

            self.num_raw_shape_controls = raw_cursor - self.num_raw_joint_controls
            self.num_raw_controls = raw_cursor
            self.raw_control_names = list(raw_control_names) if raw_control_names else inferred_raw_names
            self.gui_control_names = (
                list(gui_control_names)
                if gui_control_names
                else [f"global_{i}" for i in range(self.num_global_modes)] + list(self.raw_control_names)
            )
            self.global_indices = list(range(self.num_global_modes))

            jm_np = np.concatenate(j_cols, axis=1).astype(np.float32) if j_cols else np.zeros((J * 3, 0), dtype=np.float32)
            sm_np = np.concatenate(s_cols, axis=1).astype(np.float32) if s_cols else np.zeros((V * 3, 0), dtype=np.float32)
            self.register_buffer("joint_pca_matrix", torch.tensor(jm_np, dtype=torch.float32))
            self.register_buffer("shape_pca_matrix", torch.tensor(sm_np, dtype=torch.float32))
            self.register_buffer("gui_to_raw_global", torch.tensor(gui_to_raw_global.astype(np.float32), dtype=torch.float32))
            self.register_buffer("raw_to_global_solve", torch.tensor(raw_to_global_solve.astype(np.float32), dtype=torch.float32))

            self._mean_lt_np = mean_lt
            self._jm_np = jm_np
            self._sm_np = sm_np
            self._g2r_np = gui_to_raw_global.astype(np.float32)
            self._r2g_np = raw_to_global_solve.astype(np.float32)
        else:
            self.num_raw_joint_controls = 0
            self.num_raw_shape_controls = sum(self.regional_mode_counts.values())
            self.num_raw_controls = self.num_raw_shape_controls
            self.raw_control_names = [
                f"local_{r}_{k}" for r in self.region_names for k in range(self.regional_mode_counts[r])
            ]
            self.gui_control_names = [f"global_{i}" for i in range(self.num_global_modes)] + self.raw_control_names
            self.global_indices = list(range(self.num_global_modes))
            for rname in self.region_names:
                self.regional_joint_mode_counts[rname] = 0
                self.regional_joint_stds[rname] = np.zeros((0,), dtype=np.float32)
                self.skeleton_pca_controls[rname] = []

        self.rbf_layer = RBFLogicLayer(archetype.rig_schema.rbf_solvers) if archetype.rig_schema else RBFLogicLayer([])
        self.twist_swing_layer = (
            TwistSwingLayer(archetype.rig_schema.twist_swings) if archetype.rig_schema else TwistSwingLayer([])
        )
        self._fast_jv = (
            self.joint_estimator.vertex_joint_matrix @ self.joint_estimator.joint_joint_matrix
        ).T.astype(np.float32)
        self._mean_v_np = mean_vertices.astype(np.float32)
        self._global_basis_np = global_vertex_basis.astype(np.float32)
        self._region_bases_np = {
            rname: regional_vertex_bases[rname].astype(np.float32) for rname in self.region_names
        }
        self._floor_pivot_y = float(mean_vertices[:, 1 if archetype.up_axis.upper() == "Y" else 2].min())
        self._cached_skin_key: Optional[bytes] = None
        self._cached_skin_w: Optional[np.ndarray] = None

        # ---- UE 5.9 BodyShapeEditor 1:1 3-Layer Matrices: Symmetric -> GUI -> Raw -> PCA Delta ----
        self.sym_control_names: List[str] = []
        self.gui_to_raw_full: np.ndarray = np.zeros((0, 0), dtype=np.float32)        # (N_raw, N_gui)
        self.sym_to_gui_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)      # (N_gui, N_sym)
        self.gui_to_sym_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)      # (N_sym, N_gui)
        self.identity_vertex_eval_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)  # (3V, N_raw) M_idVert
        self.symmetric_vertex_eval_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)  # (3V, N_sym) M_symEval
        self._sym_to_regions: List[set] = []
        if self.hierarchical_mode:
            self._build_symmetric_and_linear_eval_matrices()

        # ---- UE 5.9 PoseLogicFromString: pose_rigid_* (6 DOF) + pose_driver_* (articulated core joints) ----
        self.pose_rigid_control_names: List[str] = [
            "pose_rigid_root.tx", "pose_rigid_root.ty", "pose_rigid_root.tz",
            "pose_rigid_pelvis.rx", "pose_rigid_pelvis.ry", "pose_rigid_pelvis.rz",
        ]
        self.pose_driver_control_names: List[str] = []
        self.pose_driver_joint_axis: List[Tuple[int, int]] = []  # (joint_idx, axis 0..2)
        self.pose_driver_bounds: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._build_pose_driver_controls()

    def _build_pose_driver_controls(self) -> None:
        """Build UE 5.9 PoseLogicFromString (BodyShapeEditor.cpp L350-535) pose_driver_* controls & bounds."""
        skel = self.archetype.skeleton
        if skel is None:
            return
        jnames = skel.joint_names
        core_set = set(skel.core_joint_indices) if skel.core_joint_indices else set(range(skel.num_joints))
        skip_tokens = (
            "root", "pelvis", "toe", "eye", "oris", "levator", "orbicularis",
            "oculi", "temporalis", "risorius", "tongue", "jaw", "special", "finger", "thumb", "metacarpal",
        )
        names: List[str] = []
        ja: List[Tuple[int, int]] = []
        bounds: List[Tuple[float, float]] = []
        ax_lbl = ("rx", "ry", "rz")
        for ji in sorted(core_set):
            if ji <= 0:
                continue
            jn = jnames[ji]
            jnl = jn.lower()
            if any(tok in jnl for tok in skip_tokens):
                continue
            # Major body articulation limits (wider for shoulder/hip/elbow/knee, tighter for spine/neck)
            if any(k in jnl for k in ("upperarm", "upperleg", "thigh", "lowerarm", "lowerleg", "calf")):
                lo, hi = -1.35, 1.35
            elif any(k in jnl for k in ("clavicle", "shoulder", "wrist", "foot")):
                lo, hi = -0.65, 0.65
            else:
                lo, hi = -0.55, 0.55
            for ax in range(3):
                names.append(f"pose_driver_{jn}.{ax_lbl[ax]}")
                ja.append((ji, ax))
                bounds.append((lo, hi))
        self.pose_driver_control_names = names
        self.pose_driver_joint_axis = ja
        self.pose_driver_bounds = np.asarray(bounds, dtype=np.float32) if bounds else np.zeros((0, 2), dtype=np.float32)

    def pose_driver_vector_to_rotations_torch(self, pose_vec: torch.Tensor) -> torch.Tensor:
        """Convert compact pose_driver_* vector (N_pose,) -> full joint Euler tensor (J, 3) differentiably."""
        J = self.archetype.skeleton.num_joints
        rot = torch.zeros((J, 3), dtype=pose_vec.dtype, device=pose_vec.device)
        for idx, (ji, ax) in enumerate(self.pose_driver_joint_axis):
            if idx < pose_vec.numel():
                rot[ji, ax] = pose_vec[idx]
        return rot

    def evaluate_posed_torch(
        self,
        global_coeffs: torch.Tensor,
        regional_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        regional_joint_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        pose_rotations_xyz: Optional[torch.Tensor] = None,
        pose_rigid_pelvis_rot: Optional[torch.Tensor] = None,
        pose_rigid_translation: Optional[torch.Tensor] = None,
        uniform_scale: float | torch.Tensor = 1.0,
        vertex_deltas: Optional[torch.Tensor] = None,
        vertex_delta_scale: float = 1.0,
        body_attribute: str = "both",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable coupled Shape + Skeleton + Pose (pose_driver_* + pose_rigid_*) forward evaluation.

        Returns (posed_verts (V, 3), world_matrices (J, 4, 4), inv_bind_canon (J, 4, 4), canon_verts (V, 3)).
        """
        V = self.mean_vertices.shape[0]
        J = self.archetype.skeleton.num_joints
        ax = 1 if self.archetype.up_axis.upper() == "Y" else 2
        dev = self.mean_vertices.device

        if self.hierarchical_mode:
            raw, _ = self.compose_raw_controls_torch(
                global_coeffs, regional_coeffs, regional_joint_coeffs, body_attribute=body_attribute
            )
            r_joint = raw[: self.num_raw_joint_controls]
            r_shape = raw[self.num_raw_joint_controls :]
            v_soft = self.mean_vertices
            if self.num_raw_shape_controls > 0:
                v_soft = v_soft + (self.shape_pca_matrix @ r_shape).reshape(V, 3)
            if vertex_deltas is not None and vertex_delta_scale != 0.0:
                v_soft = v_soft + vertex_deltas * vertex_delta_scale
            t_bind = self.mean_local_translations
            if self.num_raw_joint_controls > 0:
                t_bind = t_bind + (self.joint_pca_matrix @ r_joint).reshape(J, 3)
            bind_canon, inv_bind_canon = compute_bind_matrices(
                t_bind, self.rest_local_rotations, self.archetype.skeleton.parent_indices
            )
            v_canon = lbs(v_soft, self.base_skin_weights, bind_canon, self.inv_bind_mean)
            sw_t = self.base_skin_weights
        else:
            v_canon = self.evaluate_neutral_vertices_torch(
                global_coeffs, regional_coeffs, 1.0, vertex_deltas, vertex_delta_scale, regional_joint_coeffs, body_attribute
            )
            t_bind = torch.tensor(self.archetype.skeleton.rest_local_translations, dtype=torch.float32, device=dev)
            rest_r = torch.tensor(self.archetype.skeleton.rest_local_rotations_xyz, dtype=torch.float32, device=dev)
            bind_canon, inv_bind_canon = compute_bind_matrices(t_bind, rest_r, self.archetype.skeleton.parent_indices)
            sw_t = torch.tensor(self.archetype.default_skin_weights, dtype=torch.float32, device=dev)

        rest_r_t = self.rest_local_rotations if self.hierarchical_mode else torch.zeros_like(t_bind)
        delta_r = torch.zeros((J, 3), dtype=torch.float32, device=dev)
        if pose_rotations_xyz is not None:
            delta_r = delta_r + pose_rotations_xyz
        if pose_rigid_pelvis_rot is not None:
            jnames = self.archetype.skeleton.joint_names
            pelv_idx = next((i for i, n in enumerate(jnames) if n.lower() in ("pelvis", "root", "hips")), 0)
            delta_r = delta_r.clone()
            delta_r[pelv_idx] = delta_r[pelv_idx] + pose_rigid_pelvis_rot
        delta_r = self.twist_swing_layer(delta_r)

        wm_posed = forward_kinematics(t_bind, rest_r_t, self.archetype.skeleton.parent_indices, pose_rotations_xyz=delta_r)
        v_posed = lbs(v_canon, sw_t, wm_posed, inv_bind_canon)
        # Ground canonical neutral cleanly before scaling + rigid translation
        floor_y = v_canon[:, ax].min()
        shift = torch.zeros(3, dtype=v_posed.dtype, device=dev)
        shift[ax] = floor_y
        v_posed = (v_posed - shift) * uniform_scale
        if pose_rigid_translation is not None:
            v_posed = v_posed + pose_rigid_translation
        return v_posed, wm_posed, inv_bind_canon, (v_canon - shift) * uniform_scale

    def _build_symmetric_and_linear_eval_matrices(self) -> None:
        """Build UE 5.9 BodyShapeEditor.cpp (L4848-4959) 3-layer matrices:

          1. gui_to_raw_full (N_raw, N_gui) = [A_global, I_raw]
          2. sym_to_gui_matrix (N_gui, N_sym) & gui_to_sym_matrix (N_sym, N_gui)
          3. identity_vertex_eval_matrix M_idVert (3V, N_raw):
               - local_<r>_k       -> BlendshapeMatrix columns directly
               - local_joint_<r>_k -> single-axis linearized FK+LBS vertex deltas
          4. symmetric_vertex_eval_matrix M_symEval (3V, N_sym) = M_idVert @ M_gui2raw @ M_sym2gui
        """
        V = self._mean_v_np.shape[0]
        J = self.archetype.skeleton.num_joints
        K_g = self.num_global_modes
        N_rj = self.num_raw_joint_controls
        N_raw = self.num_raw_controls
        N_gui = K_g + N_raw
        ax = 1 if self.archetype.up_axis.upper() == "Y" else 2

        # 1) Full GUI -> Raw matrix: raw = [A_global, I_raw] @ [global; local_raw]
        M_g2r = np.zeros((N_raw, N_gui), dtype=np.float32)
        if K_g > 0:
            M_g2r[:, :K_g] = self._g2r_np
        M_g2r[:, K_g:] = np.eye(N_raw, dtype=np.float32)
        self.gui_to_raw_full = M_g2r

        # 2) SymmetricControls (mirrors rig/SymmetricControls.h): pair L/R regions when bilateral
        reg_partner = {r.name: r.symmetric_partner for r in self.archetype.regions}
        use_bilateral = self.archetype.symmetry_mode == "bilateral"

        sym_cols: List[Tuple[str, List[int], set]] = []
        # Global controls are inherently symmetric (1:1)
        for gi in range(K_g):
            sym_cols.append((f"global_{gi}", [gi], {"global"}))

        # Pair regional joint controls & regional shape controls
        for kind_prefix, ctrl_map in [("local_joint", self.skeleton_pca_controls), ("local", self.shape_pca_controls)]:
            visited: set = set()
            for rname in self.region_names:
                if rname in visited:
                    continue
                idxs = ctrl_map.get(rname, [])
                partner = reg_partner.get(rname) if use_bilateral else None
                p_idxs = ctrl_map.get(partner, []) if (partner and partner in ctrl_map and partner != rname) else []
                if partner and p_idxs and len(p_idxs) == len(idxs):
                    visited.add(rname)
                    visited.add(partner)
                    reg_tags = {rname, partner, f"joint_{rname}", f"joint_{partner}"} if kind_prefix == "local_joint" else {rname, partner}
                    for k, (ri, pi) in enumerate(zip(idxs, p_idxs)):
                        sym_cols.append((f"{kind_prefix}_{rname}_sym_{k}", [K_g + ri, K_g + pi], reg_tags))
                else:
                    visited.add(rname)
                    reg_tags = {rname, f"joint_{rname}"} if kind_prefix == "local_joint" else {rname}
                    for k, ri in enumerate(idxs):
                        sym_cols.append((f"{kind_prefix}_{rname}_{k}", [K_g + ri], reg_tags))

        N_sym = len(sym_cols)
        M_s2g = np.zeros((N_gui, N_sym), dtype=np.float32)
        M_g2s = np.zeros((N_sym, N_gui), dtype=np.float32)
        self.sym_control_names = []
        self._sym_to_regions = []
        for si, (sname, g_list, rtags) in enumerate(sym_cols):
            self.sym_control_names.append(sname)
            self._sym_to_regions.append(rtags)
            w_inv = 1.0 / float(len(g_list))
            for gi in g_list:
                M_s2g[gi, si] = 1.0
                M_g2s[si, gi] = w_inv
        self.sym_to_gui_matrix = M_s2g
        self.gui_to_sym_matrix = M_g2s

        # 3) M_idVert (3V, N_raw): BlendshapeMatrix cols for local_* + linearized FK+LBS cols for local_joint_*
        M_idVert = np.zeros((3 * V, N_raw), dtype=np.float32)
        if self._sm_np.shape[1] > 0:
            M_idVert[:, N_rj:] = self._sm_np

        if N_rj > 0:
            with torch.no_grad():
                dev = self.mean_vertices.device
                # Batch ALL N_rj single-axis joint perturbations in 1 vectorized FK + LBS call (<15 ms!)
                steps = np.zeros(N_rj, dtype=np.float32)
                for rname in self.region_names:
                    j_idxs = self.skeleton_pca_controls.get(rname, [])
                    if j_idxs:
                        steps[j_idxs] = np.maximum(self.regional_joint_stds[rname], 1e-3)
                # Build (N_rj, J, 3) perturbed local translations
                jm_cols = self._jm_np.T.reshape(N_rj, J, 3) * steps[:, None, None]
                lt_batch = self.mean_local_translations.unsqueeze(0) + torch.tensor(jm_cols, dtype=torch.float32, device=dev)
                lr_batch = self.rest_local_rotations.unsqueeze(0).expand(N_rj, -1, -1)
                wm_batch = forward_kinematics(lt_batch, lr_batch, self.archetype.skeleton.parent_indices)
                v0_batch = self.mean_vertices.unsqueeze(0).expand(N_rj, -1, -1)
                inv_b_batch = self.inv_bind_mean.unsqueeze(0).expand(N_rj, -1, -1, -1)
                v_pert = lbs(v0_batch, self.base_skin_weights, wm_batch, inv_b_batch)
                # Preserve floor grounding identically to _eval_hierarchical_neutral!
                floor_delta = v_pert[:, :, ax].min(dim=1).values - self._floor_pivot_y
                v_pert[:, :, ax] = v_pert[:, :, ax] - floor_delta.unsqueeze(1)
                dv = (v_pert - self.mean_vertices.unsqueeze(0)).reshape(N_rj, 3 * V).cpu().numpy()
                M_idVert[:, :N_rj] = (dv / steps[:, None]).T.astype(np.float32)

        self.identity_vertex_eval_matrix = M_idVert
        self.symmetric_vertex_eval_matrix = (M_idVert @ M_g2r) @ M_s2g

    def state_to_gui_vector(self, state: BodyState) -> np.ndarray:
        """Pack BodyState into flat UE-aligned GUI control vector [global_0..G-1, local_joint_*, local_shape_*]."""
        K_g = self.num_global_modes
        N_raw = self.num_raw_controls
        gui = np.zeros(K_g + N_raw, dtype=np.float32)
        if K_g > 0 and state.global_coeffs.size > 0:
            n = min(K_g, state.global_coeffs.size)
            gui[:n] = state.global_coeffs[:n]
        for rname in self.region_names:
            j_idxs = self.skeleton_pca_controls.get(rname, [])
            if j_idxs and rname in state.regional_joint_coeffs:
                jc = state.regional_joint_coeffs[rname]
                n = min(len(j_idxs), jc.size)
                gui[K_g + np.array(j_idxs[:n])] = jc[:n]
            s_idxs = self.shape_pca_controls.get(rname, [])
            if s_idxs and rname in state.regional_coeffs:
                sc = state.regional_coeffs[rname]
                n = min(len(s_idxs), sc.size)
                gui[K_g + np.array(s_idxs[:n])] = sc[:n]
        return gui

    def gui_vector_to_state(self, state: BodyState, gui: np.ndarray) -> None:
        """Unpack flat GUI control vector back into BodyState (global + regional joint + regional shape)."""
        K_g = self.num_global_modes
        if K_g > 0:
            state.global_coeffs = gui[:K_g].astype(np.float32).copy()
        for rname in self.region_names:
            j_idxs = self.skeleton_pca_controls.get(rname, [])
            if j_idxs:
                state.regional_joint_coeffs[rname] = gui[K_g + np.array(j_idxs)].astype(np.float32).copy()
            s_idxs = self.shape_pca_controls.get(rname, [])
            if s_idxs:
                state.regional_coeffs[rname] = gui[K_g + np.array(s_idxs)].astype(np.float32).copy()

    def register_measurement(self, spec: MeasurementContourSpec) -> None:
        """Dynamically add or replace an extensible custom measurement constraint without retraining."""
        V = self.archetype.num_vertices
        kind = spec.kind.lower()
        if kind not in ("axis", "height", "circumference", "indexed_line", "sampled_line", "distance", "semantic"):
            raise ValueError(f"Unsupported measurement kind '{spec.kind}'")
        if kind != "semantic":
            for vi in spec.vertex_indices:
                if vi < 0 or vi >= V:
                    raise ValueError(f"Measurement '{spec.name}' vertex index {vi} out of bounds [0, {V})")
        # Replace if same name exists, else append
        for i, existing in enumerate(self.archetype.measurements):
            if existing.name == spec.name:
                self.archetype.measurements[i] = spec
                return
        self.archetype.measurements.append(spec)

    def create_state(self) -> BodyState:
        return BodyState(
            global_coeffs=np.zeros(self.num_global_modes, dtype=np.float32),
            regional_coeffs={r: np.zeros(self.regional_mode_counts[r], dtype=np.float32) for r in self.region_names},
            regional_joint_coeffs={
                r: np.zeros(self.regional_joint_mode_counts.get(r, 0), dtype=np.float32) for r in self.region_names
            },
            body_attribute="both",
            semantic_values=self.semantic_map.default_semantics() if self.semantic_map else {},
            skeleton_proportion_scales={sp.name: 1.0 for sp in self.archetype.skeleton_proportions},
            skin_mode_deltas=np.zeros(self.skin_pca.total_modes, dtype=np.float32) if self.skin_pca else None,
        )

    def compose_raw_controls_np(self, state: BodyState) -> Tuple[np.ndarray, np.ndarray]:
        """MetaHuman exact raw = A_global @ global + [local_joint; local_shape], and global_hat = M_r2g @ raw."""
        if not self.hierarchical_mode:
            return np.zeros((0,), dtype=np.float32), state.global_coeffs.astype(np.float32)

        raw = np.zeros(self.num_raw_controls, dtype=np.float32)
        if self.num_global_modes > 0 and state.global_coeffs.size > 0:
            g = state.global_coeffs.astype(np.float32)
            raw += self._g2r_np @ g

        # Add local skeleton PCA controls (local_joint_<r>_*)
        for rname in self.region_names:
            idxs = self.skeleton_pca_controls.get(rname, [])
            if idxs and rname in state.regional_joint_coeffs:
                rc = state.regional_joint_coeffs[rname]
                n = min(len(idxs), len(rc))
                if n > 0:
                    raw[idxs[:n]] += rc[:n].astype(np.float32)

        # Add local shape PCA controls (local_<r>_*)
        for rname in self.region_names:
            idxs = self.shape_pca_controls.get(rname, [])
            if idxs and rname in state.regional_coeffs:
                rc = state.regional_coeffs[rname]
                n = min(len(idxs), len(rc))
                if n > 0:
                    raw[idxs[:n]] += rc[:n].astype(np.float32)

        # Apply MetaHuman BodyAttribute filter ("both" | "skeleton" | "shape")
        attr = (state.body_attribute or "both").lower()
        if attr == "skeleton":
            raw[self.num_raw_joint_controls :] = 0.0
        elif attr == "shape":
            raw[: self.num_raw_joint_controls] = 0.0

        # Project total raw back to global space via exact pseudoinverse (BodyShapeEditor.cpp L4862!)
        global_hat = (self._r2g_np @ raw).astype(np.float32)
        return raw, global_hat

    def compose_raw_controls_torch(
        self,
        global_coeffs: torch.Tensor,
        regional_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        regional_joint_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        body_attribute: str = "both",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable MetaHuman raw = A_global @ g + [local_joint; local_shape], global_hat = M_r2g @ raw."""
        dev = self.mean_vertices.device
        raw = torch.zeros(self.num_raw_controls, dtype=torch.float32, device=dev)
        if self.num_global_modes > 0 and global_coeffs.numel() > 0:
            raw = raw + self.gui_to_raw_global @ global_coeffs

        if regional_joint_coeffs:
            local_j_parts = []
            for rname in self.region_names:
                kj = self.regional_joint_mode_counts.get(rname, 0)
                if kj == 0:
                    continue
                if rname in regional_joint_coeffs and regional_joint_coeffs[rname].numel() == kj:
                    local_j_parts.append(regional_joint_coeffs[rname])
                else:
                    local_j_parts.append(torch.zeros(kj, dtype=torch.float32, device=dev))
            if local_j_parts:
                lj = torch.cat(local_j_parts, dim=0)
                raw = torch.cat([raw[: self.num_raw_joint_controls] + lj, raw[self.num_raw_joint_controls :]], dim=0)

        if regional_coeffs:
            local_s_parts = []
            for rname in self.region_names:
                ks = self.regional_mode_counts.get(rname, 0)
                if ks == 0:
                    continue
                if rname in regional_coeffs and regional_coeffs[rname].numel() == ks:
                    local_s_parts.append(regional_coeffs[rname])
                else:
                    local_s_parts.append(torch.zeros(ks, dtype=torch.float32, device=dev))
            if local_s_parts:
                ls = torch.cat(local_s_parts, dim=0)
                raw = torch.cat([raw[: self.num_raw_joint_controls], raw[self.num_raw_joint_controls :] + ls], dim=0)

        attr = (body_attribute or "both").lower()
        if attr == "skeleton":
            raw = torch.cat([raw[: self.num_raw_joint_controls], torch.zeros(self.num_raw_shape_controls, dtype=torch.float32, device=dev)], dim=0)
        elif attr == "shape":
            raw = torch.cat([torch.zeros(self.num_raw_joint_controls, dtype=torch.float32, device=dev), raw[self.num_raw_joint_controls :]], dim=0)

        global_hat = self.raw_to_global_solve @ raw
        return raw, global_hat

    def apply_semantics_to_state(self, state: BodyState, semantic_updates: Dict[str, float]) -> None:
        """Optional dataset-label shortcut projecting semantic attributes into global_0..G space."""
        state.semantic_values.update({k: float(v) for k, v in semantic_updates.items()})
        if self.semantic_map is not None:
            state.global_coeffs = self.semantic_map.predict_latent(state.semantic_values)

    def blend_states(
        self,
        states: List[BodyState],
        weights: List[float],
        attribute: str = "both",
        base_state: Optional[BodyState] = None,
    ) -> BodyState:
        """MetaHuman BodyShapeEditor::Blend supporting Both / Skeleton-only / Shape-only blending."""
        out = base_state.clone() if base_state is not None else self.create_state()
        w_sum = float(sum(weights))
        if w_sum <= 1e-8 or not states:
            return out
        wn = [float(w) / w_sum for w in weights]

        if not self.hierarchical_mode:
            g = np.zeros_like(out.global_coeffs)
            r = {k: np.zeros_like(v) for k, v in out.regional_coeffs.items()}
            sc = 0.0
            for st, alpha in zip(states, wn):
                g += alpha * st.global_coeffs
                sc += alpha * st.uniform_scale
                for rk in r:
                    if rk in st.regional_coeffs:
                        r[rk] += alpha * st.regional_coeffs[rk]
            out.global_coeffs = g
            out.regional_coeffs = r
            out.uniform_scale = float(sc)
            return out

        base_raw, _ = self.compose_raw_controls_np(out)
        blended_raw = np.zeros_like(base_raw)
        sc = 0.0
        for st, alpha in zip(states, wn):
            r_i, _ = self.compose_raw_controls_np(st)
            blended_raw += alpha * r_i
            sc += alpha * st.uniform_scale

        attr = attribute.lower()
        final_raw = base_raw.copy()
        if attr == "both":
            final_raw = blended_raw
            out.uniform_scale = float(sc)
        elif attr == "skeleton":
            final_raw[: self.num_raw_joint_controls] = blended_raw[: self.num_raw_joint_controls]
        elif attr == "shape":
            final_raw[self.num_raw_joint_controls :] = blended_raw[self.num_raw_joint_controls :]

        # Decompose final_raw cleanly into global_hat + local residuals!
        g_hat = (self._r2g_np @ final_raw).astype(np.float32)
        res = (final_raw - self._g2r_np @ g_hat).astype(np.float32)
        out.global_coeffs = g_hat
        for rname in self.region_names:
            j_idx = self.skeleton_pca_controls.get(rname, [])
            if j_idx:
                out.regional_joint_coeffs[rname] = res[j_idx].copy()
            s_idx = self.shape_pca_controls.get(rname, [])
            if s_idx:
                out.regional_coeffs[rname] = res[s_idx].copy()
        return out

    def evaluate_neutral_vertices_torch(
        self,
        global_coeffs: torch.Tensor,
        regional_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        uniform_scale: float | torch.Tensor = 1.0,
        vertex_deltas: Optional[torch.Tensor] = None,
        vertex_delta_scale: float = 1.0,
        regional_joint_coeffs: Optional[Dict[str, torch.Tensor]] = None,
        body_attribute: str = "both",
    ) -> torch.Tensor:
        """Differentiable neutral A-pose surface shape evaluation (V, 3) through exact Hierarchical PCA."""
        V = self.mean_vertices.shape[0]
        J = self.archetype.skeleton.num_joints
        ax = 1 if self.archetype.up_axis.upper() == "Y" else 2

        if self.hierarchical_mode:
            raw, _ = self.compose_raw_controls_torch(
                global_coeffs, regional_coeffs, regional_joint_coeffs, body_attribute=body_attribute
            )
            r_joint = raw[: self.num_raw_joint_controls]
            r_shape = raw[self.num_raw_joint_controls :]

            v_soft = self.mean_vertices
            if self.num_raw_shape_controls > 0:
                v_soft = v_soft + (self.shape_pca_matrix @ r_shape).reshape(V, 3)
            if vertex_deltas is not None and vertex_delta_scale != 0.0:
                v_soft = v_soft + vertex_deltas * vertex_delta_scale

            t_bind = self.mean_local_translations
            if self.num_raw_joint_controls > 0:
                t_bind = t_bind + (self.joint_pca_matrix @ r_joint).reshape(J, 3)

            bind_new = forward_kinematics(t_bind, self.rest_local_rotations, self.archetype.skeleton.parent_indices)
            v = lbs(v_soft, self.base_skin_weights, bind_new, self.inv_bind_mean)

            # Ground feet at Y=0 (or Z=0) cleanly while preserving gradients
            floor_y = v[:, ax].min()
            shift = torch.zeros(3, dtype=v.dtype, device=v.device)
            shift[ax] = floor_y
            v = (v - shift) * uniform_scale
            return v

        # Legacy v2 path
        v = self.mean_vertices
        if self.num_global_modes > 0 and global_coeffs.numel() > 0:
            v = v + (self.global_basis @ global_coeffs).reshape(V, 3)
        if regional_coeffs:
            for idx, rname in enumerate(self.region_names):
                if rname in regional_coeffs and self.regional_mode_counts[rname] > 0:
                    basis = getattr(self, f"region_basis_{idx}")
                    v = v + (basis @ regional_coeffs[rname]).reshape(V, 3)
        if vertex_deltas is not None and vertex_delta_scale != 0.0:
            v = v + vertex_deltas * vertex_delta_scale
        pivot = torch.zeros(3, dtype=v.dtype, device=v.device)
        pivot[ax] = self.mean_vertices[:, ax].min()
        v = pivot + (v - pivot) * uniform_scale
        return v

    def predict_skin_weights(
        self,
        global_coeffs: np.ndarray,
        skin_mode_deltas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict adaptive per-vertex skinning weights (V, J) driven by projected global_hat."""
        if self.skin_pca is not None:
            return self.skin_pca.predict(
                global_coeffs,
                normalize_rows=True,
                clamp_nonneg=True,
                mode_deltas=skin_mode_deltas,
            )
        assert self.archetype.default_skin_weights is not None
        return self.archetype.default_skin_weights.copy()

    def predict_rbf_joint_matrix(self, global_coeffs: np.ndarray, uniform_scale: float = 1.0) -> np.ndarray:
        """Predict adaptive RBF corrective joint matrix (J * dof, num_rbf_controls) driven by global_hat."""
        J = self.archetype.skeleton.num_joints
        dof = self.archetype.rig_schema.dof_per_joint if self.archetype.rig_schema else 6
        n_rbf = self.archetype.rig_schema.num_rbf_controls if self.archetype.rig_schema else 0
        if self.rbf_pca is None or n_rbf == 0:
            return np.zeros((J * dof, n_rbf), dtype=np.float32)
        mat = self.rbf_pca.predict(global_coeffs)
        if abs(uniform_scale - 1.0) > 1e-6:
            mat = mat.copy()
            for j in range(J):
                mat[j * dof : j * dof + 3, :] *= float(uniform_scale)
        return mat

    def _apply_skeleton_proportions(
        self,
        neutral_v: torch.Tensor,
        local_t: np.ndarray,
        local_r: np.ndarray,
        skin_w: np.ndarray,
        prop_scales: Dict[str, float],
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        """Optional explicit bone-scale multipliers (kept for backward compatibility)."""
        active = {k: float(v) for k, v in prop_scales.items() if abs(float(v) - 1.0) > 1e-4}
        if not active or not self.archetype.skeleton_proportions:
            dev = neutral_v.device
            bm = forward_kinematics(
                torch.tensor(local_t, dtype=torch.float32, device=dev),
                torch.tensor(local_r, dtype=torch.float32, device=dev),
                self.archetype.skeleton.parent_indices,
            )
            return neutral_v, local_t, local_r, bm[:, :3, 3].cpu().numpy()

        dev = neutral_v.device
        skel = self.archetype.skeleton
        prop_map = {sp.name: sp for sp in self.archetype.skeleton_proportions}
        new_lt = local_t.copy()
        for pname, sc in active.items():
            if pname not in prop_map:
                continue
            sp = prop_map[pname]
            sc_c = float(np.clip(sc, sp.min_scale, sp.max_scale))
            for j_idx in sp.joint_indices:
                if 0 <= j_idx < skel.num_joints:
                    for ax in sp.scale_axes:
                        new_lt[j_idx, ax] *= sc_c

        with torch.no_grad():
            lt0 = torch.tensor(local_t, dtype=torch.float32, device=dev)
            lr0 = torch.tensor(local_r, dtype=torch.float32, device=dev)
            lt1 = torch.tensor(new_lt, dtype=torch.float32, device=dev)
            _, inv_bind0 = compute_bind_matrices(lt0, lr0, skel.parent_indices)
            bind1 = forward_kinematics(lt1, lr0, skel.parent_indices)
            sw_t = torch.tensor(skin_w, dtype=torch.float32, device=dev)
            warped_v = lbs(neutral_v, sw_t, bind1, inv_bind0)
            up_ax = 1 if self.archetype.up_axis.upper() == "Y" else 2
            floor_shift = float(warped_v[:, up_ax].min().item())
            warped_v = warped_v.clone()
            warped_v[:, up_ax] -= floor_shift
            world_j = bind1[:, :3, 3].cpu().numpy()
            world_j[:, up_ax] -= floor_shift

        re_lt, re_lr = fix_joint_orients(skel, world_j, warped_v.cpu().numpy(), self.archetype.vertices)
        return warped_v, re_lt, re_lr, world_j

    def _eval_hierarchical_neutral(
        self,
        state: BodyState,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fast MetaHuman v3 neutral evaluation: returns (neutral_v, local_t, world_j, global_hat, raw)."""
        V = self._mean_v_np.shape[0]
        J = self.archetype.skeleton.num_joints
        ax = 1 if self.archetype.up_axis.upper() == "Y" else 2
        dev = self.mean_vertices.device

        raw, global_hat = self.compose_raw_controls_np(state)
        r_joint = raw[: self.num_raw_joint_controls]
        r_shape = raw[self.num_raw_joint_controls :]

        v_soft = self._mean_v_np.copy()
        if self.num_raw_shape_controls > 0 and float(np.max(np.abs(r_shape))) > 1e-8:
            v_soft += (self._sm_np @ r_shape).reshape(V, 3)
        if state.vertex_deltas is not None and state.vertex_delta_scale != 0.0:
            v_soft += state.vertex_deltas * float(state.vertex_delta_scale)

        t_bind = self._mean_lt_np.copy()
        if self.num_raw_joint_controls > 0 and float(np.max(np.abs(r_joint))) > 1e-8:
            t_bind += (self._jm_np @ r_joint).reshape(J, 3)

        with torch.no_grad():
            t_t = torch.tensor(t_bind, dtype=torch.float32, device=dev)
            v_soft_t = torch.tensor(v_soft, dtype=torch.float32, device=dev)
            bind_new, inv_bind_new = compute_bind_matrices(t_t, self.rest_local_rotations, self.archetype.skeleton.parent_indices)
            v_t = lbs(v_soft_t, self.base_skin_weights, bind_new, self.inv_bind_mean)

            # Preserve custom conformed stance as the active neutral baseline (NO forced Unpose unless pose_blend > 0!)
            if state.conformed_pose_rotations_xyz is not None and (1.0 - float(state.pose_blend)) > 1e-4:
                stance_f = 1.0 - float(np.clip(state.pose_blend, 0.0, 1.0))
                stance_r = torch.tensor(state.conformed_pose_rotations_xyz * stance_f, dtype=torch.float32, device=dev)
                if state.enable_twist_swing:
                    stance_r = self.twist_swing_layer(stance_r)
                bind_stance = forward_kinematics(t_t, self.rest_local_rotations, self.archetype.skeleton.parent_indices, pose_rotations_xyz=stance_r)
                v_t = lbs(v_t, self.base_skin_weights, bind_stance, inv_bind_new)
                wj_np = bind_stance[:, :3, 3].cpu().numpy()
            else:
                wj_np = bind_new[:, :3, 3].cpu().numpy()

            floor_y = float(v_t[:, ax].min().item())
            v_np = v_t.cpu().numpy()

        v_np[:, ax] -= floor_y
        wj_np[:, ax] -= floor_y
        sc = float(state.uniform_scale)
        if abs(sc - 1.0) > 1e-6:
            v_np *= sc
            wj_np *= sc

        # Mirrors UE 5.9 BodyShapeEditor.cpp L1994-2005:
        #   - CoreJoints      -> driven by Skeleton PCA above (+ optional non-parametric JointEstimator delta if vertex_deltas active)
        #   - DependentJoints -> derived from CoreJoints via M_jj (JointJointMatrix)
        #   - SurfaceJoints   -> snapped directly to surface vertices via M_jv (weight == 1.0)
        skel = self.archetype.skeleton
        if state.vertex_deltas is not None and state.vertex_delta_scale != 0.0 and float(np.max(np.abs(state.vertex_deltas))) > 1e-6:
            dv_nonparam = (state.vertex_deltas * float(state.vertex_delta_scale) * sc).astype(np.float32)
            dj = (self._fast_jv @ dv_nonparam).astype(np.float32)
            for ji in skel.dependent_joint_indices:
                if "_null" in skel.joint_names[ji]:
                    dj[ji] = dj[skel.parent_indices[ji]]
            wj_np = wj_np + dj
        # Interior helpers can reference surface anchors in M_jj.
        for ji, vi in skel.surface_joint_vertex_map.items():
            if 0 <= ji < J and 0 <= vi < V:
                wj_np[ji] = v_np[vi]
        if skel.dependent_joint_indices:
            jjm = self.joint_estimator.joint_joint_matrix  # (J, J)
            dep_pos = (wj_np.T @ jjm).T.astype(np.float32)
            for ji in skel.dependent_joint_indices:
                # Terminal markers lie beyond the last phalanx. Keep their
                # FK offset instead of clamping them to the anchor hull.
                if "_null" in skel.joint_names[ji]:
                    continue
                # Only overwrite when off-diagonal coupling weights exist for this dependent joint
                if float(np.abs(jjm[:, ji]).sum() - abs(float(jjm[ji, ji]))) > 1e-5:
                    wj_np[ji] = dep_pos[ji]

        # Post-fit Humanoit-aligned Proportions & Breasts/Glutes sculpt extensions (bind-space joint+skin warps)
        if state.sculpt_ext is not None and not state.sculpt_ext.is_identity():
            v_np, wj_np = apply_body_sculpt_extensions(
                v_np, wj_np, skel.joint_names, state.sculpt_ext,
                surface_joint_vertex_map=skel.surface_joint_vertex_map,
                up_axis=ax,
            )

        if not hasattr(self, "_rest_world_rots_np"):
            self._rest_world_rots_np = forward_kinematics(
                torch.tensor(skel.rest_local_translations, dtype=torch.float32),
                torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32),
                skel.parent_indices,
            )[:, :3, :3].numpy().astype(np.float32)
        R_rw = self._rest_world_rots_np
        local_t = np.array(
            [wj_np[j] if p < 0 else (R_rw[p].T @ (wj_np[j] - wj_np[p])) for j, p in enumerate(skel.parent_indices)],
            dtype=np.float32,
        )
        return v_np.astype(np.float32), local_t, wj_np.astype(np.float32), global_hat, raw

    def evaluate_fast_interactive(
        self,
        state: BodyState,
        evaluate_pose: bool = True,
        compute_measurements: bool = True,
    ) -> Dict[str, object]:
        """Ultra-fast (<3 ms) interactive evaluation for 60 FPS Studio."""
        ax = 1 if self.archetype.up_axis.upper() == "Y" else 2
        skel = self.archetype.skeleton
        dev = self.mean_vertices.device

        if self.hierarchical_mode:
            v, local_t, world_j, global_hat, _ = self._eval_hierarchical_neutral(state)
        else:
            V = self._mean_v_np.shape[0]
            v = self._mean_v_np.copy()
            if self.num_global_modes > 0 and state.global_coeffs.size > 0:
                v += (self._global_basis_np @ state.global_coeffs).reshape(V, 3)
            for rname, rcoeff in state.regional_coeffs.items():
                if rcoeff.size > 0 and float(np.max(np.abs(rcoeff))) > 1e-7:
                    v += (self._region_bases_np[rname] @ rcoeff).reshape(V, 3)
            if state.vertex_deltas is not None and state.vertex_delta_scale != 0.0:
                v += state.vertex_deltas * float(state.vertex_delta_scale)
            if abs(state.uniform_scale - 1.0) > 1e-6:
                v[:, 0] *= float(state.uniform_scale)
                v[:, 2 if ax == 1 else 1] *= float(state.uniform_scale)
                v[:, ax] = self._floor_pivot_y + (v[:, ax] - self._floor_pivot_y) * float(state.uniform_scale)
            world_j = (self._fast_jv @ v).astype(np.float32)
            if not hasattr(self, "_rest_world_rots_np"):
                self._rest_world_rots_np = forward_kinematics(
                    torch.tensor(skel.rest_local_translations, dtype=torch.float32),
                    torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32),
                    skel.parent_indices,
                )[:, :3, :3].numpy().astype(np.float32)
            R_rw = self._rest_world_rots_np
            local_t = np.array(
                [world_j[j] if p < 0 else (R_rw[p].T @ (world_j[j] - world_j[p])) for j, p in enumerate(skel.parent_indices)],
                dtype=np.float32,
            )
            global_hat = state.global_coeffs.astype(np.float32)

        has_skel_props = any(abs(float(sc) - 1.0) > 1e-4 for sc in state.skeleton_proportion_scales.values())
        has_pose = evaluate_pose and state.pose_rotations_xyz is not None

        if has_skel_props or has_pose:
            sk_key = global_hat.tobytes() + (
                b"" if state.skin_mode_deltas is None else state.skin_mode_deltas.tobytes()
            )
            if sk_key != self._cached_skin_key or self._cached_skin_w is None:
                self._cached_skin_w = self.predict_skin_weights(global_hat, state.skin_mode_deltas)
                self._cached_skin_key = sk_key
            skin_w = self._cached_skin_w
            local_r = skel.rest_local_rotations_xyz.copy()
            v_t = torch.tensor(v, dtype=torch.float32, device=dev)

            if has_skel_props:
                prop_map = {sp.name: sp for sp in self.archetype.skeleton_proportions}
                new_lt = local_t.copy()
                for pname, sc in state.skeleton_proportion_scales.items():
                    if abs(float(sc) - 1.0) > 1e-4 and pname in prop_map:
                        sp = prop_map[pname]
                        sc_c = float(np.clip(sc, sp.min_scale, sp.max_scale))
                        for j_idx in sp.joint_indices:
                            if 0 <= j_idx < skel.num_joints:
                                for axis_i in sp.scale_axes:
                                    new_lt[j_idx, axis_i] *= sc_c
                with torch.no_grad():
                    lt0 = torch.tensor(local_t, dtype=torch.float32, device=dev)
                    lr0 = torch.tensor(local_r, dtype=torch.float32, device=dev)
                    lt1 = torch.tensor(new_lt, dtype=torch.float32, device=dev)
                    _, inv_b0 = compute_bind_matrices(lt0, lr0, skel.parent_indices)
                    bind1 = forward_kinematics(lt1, lr0, skel.parent_indices)
                    sw_t = torch.tensor(skin_w, dtype=torch.float32, device=dev)
                    v_t = lbs(v_t, sw_t, bind1, inv_b0)
                    floor_shift = float(v_t[:, ax].min().item())
                    v_t[:, ax] -= floor_shift
                    world_j = bind1[:, :3, 3].cpu().numpy()
                    world_j[:, ax] -= floor_shift
                    R_rw = self._rest_world_rots_np
                    local_t = np.array(
                        [world_j[j] if p < 0 else (R_rw[p].T @ (world_j[j] - world_j[p])) for j, p in enumerate(skel.parent_indices)],
                        dtype=np.float32,
                    )
                    v = v_t.cpu().numpy()

            out_v = v
            if has_pose:
                with torch.no_grad():
                    lt_t = torch.tensor(local_t, dtype=torch.float32, device=dev)
                    lr_t = torch.tensor(local_r, dtype=torch.float32, device=dev)
                    _, inv_b = compute_bind_matrices(lt_t, lr_t, skel.parent_indices)
                    pose_r = torch.tensor(state.pose_rotations_xyz, dtype=torch.float32, device=dev)
                    delta_t = torch.zeros_like(lt_t)
                    delta_r = pose_r.clone()
                    if self.rbf_pca is not None and state.rbf_scale != 0.0:
                        rbf_mat = self.predict_rbf_joint_matrix(global_hat, state.uniform_scale) * float(state.rbf_scale)
                        if rbf_mat.size > 0:
                            rbf_act = self.rbf_layer(pose_r)
                            dof = self.archetype.rig_schema.dof_per_joint if self.archetype.rig_schema else 6
                            rbf_d = (torch.tensor(rbf_mat, dtype=torch.float32, device=dev) @ rbf_act).reshape(skel.num_joints, dof)
                            delta_t = delta_t + rbf_d[:, :3]
                            delta_r = delta_r + rbf_d[:, 3:6]
                    if state.enable_twist_swing:
                        delta_r = self.twist_swing_layer(delta_r)
                    wm = forward_kinematics(lt_t + delta_t, lr_t, skel.parent_indices, pose_rotations_xyz=delta_r)
                    sw_t = torch.tensor(skin_w, dtype=torch.float32, device=dev)
                    out_v = lbs(v_t, sw_t, wm, inv_b).cpu().numpy()
                    world_j = wm[:, :3, 3].cpu().numpy()
        else:
            out_v = v

        meas = {}
        if compute_measurements:
            raw_cur = self.compose_raw_controls_np(state)[0] if self.hierarchical_mode else None
            for m_spec in self.archetype.measurements:
                meas[m_spec.name] = compute_measurement_np(v, m_spec, raw_controls=raw_cur)

        return {
            "vertices": out_v.astype(np.float32),
            "neutral_vertices": v.astype(np.float32),
            "world_joints": world_j.astype(np.float32),
            "measurements": meas,
            "global_hat": global_hat,
        }

    def evaluate_state(
        self,
        state: BodyState,
        evaluate_pose: bool = True,
    ) -> Dict[str, object]:
        """Full precision evaluation (Hierarchical Skeleton/Shape PCA + FixJointOrients + Skin/RBF SparsePCA + Pose)."""
        dev = self.mean_vertices.device
        skel = self.archetype.skeleton

        if self.hierarchical_mode:
            neutral_np, _, world_j, global_hat, _ = self._eval_hierarchical_neutral(state)
            neutral_v = torch.tensor(neutral_np, dtype=torch.float32, device=dev)
            # Recompute clean shortest-arc bind pose orientations from Hierarchical Skeleton PCA positions
            local_t, local_r = fix_joint_orients(skel, world_j, neutral_np, self.archetype.vertices)
        else:
            with torch.no_grad():
                g_t = torch.tensor(state.global_coeffs, dtype=torch.float32, device=dev)
                r_t = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in state.regional_coeffs.items()}
                vd_t = None if state.vertex_deltas is None else torch.tensor(state.vertex_deltas, dtype=torch.float32, device=dev)
                neutral_v = self.evaluate_neutral_vertices_torch(g_t, r_t, state.uniform_scale, vd_t, state.vertex_delta_scale)
                neutral_np = neutral_v.cpu().numpy()
            local_t, local_r, world_j = self.joint_estimator.estimate_local_bind_pose(skel, neutral_np, self.archetype.vertices)
            global_hat = state.global_coeffs.astype(np.float32)

        # Skinning & RBF SparseMatrixPCA driven strictly by projected global_hat!
        skin_w = self.predict_skin_weights(global_hat, state.skin_mode_deltas)

        # Optional explicit proportion scales (identity when unused)
        neutral_v, local_t, local_r, world_j = self._apply_skeleton_proportions(
            neutral_v, local_t, local_r, skin_w, state.skeleton_proportion_scales
        )
        neutral_np = neutral_v.cpu().numpy()

        raw_cur = self.compose_raw_controls_np(state)[0] if self.hierarchical_mode else None
        meas = {
            m_spec.name: compute_measurement_np(neutral_np, m_spec, raw_controls=raw_cur)
            for m_spec in self.archetype.measurements
        }

        rbf_mat = self.predict_rbf_joint_matrix(global_hat, state.uniform_scale) * float(state.rbf_scale)

        out_verts = neutral_np
        with torch.no_grad():
            lt_t = torch.tensor(local_t, dtype=torch.float32, device=dev)
            lr_pose_base = torch.tensor(local_r, dtype=torch.float32, device=dev)
            bind_mats, inv_bind = compute_bind_matrices(lt_t, lr_pose_base, skel.parent_indices)

            if evaluate_pose and state.pose_rotations_xyz is not None:
                pose_r = torch.tensor(state.pose_rotations_xyz, dtype=torch.float32, device=dev)
                delta_t = torch.zeros_like(lt_t)
                delta_r = pose_r.clone()
                if rbf_mat.size > 0 and state.rbf_scale != 0.0:
                    rbf_act = self.rbf_layer(pose_r)
                    dof = self.archetype.rig_schema.dof_per_joint if self.archetype.rig_schema else 6
                    J = skel.num_joints
                    rbf_delta = (torch.tensor(rbf_mat, dtype=torch.float32, device=dev) @ rbf_act).reshape(J, dof)
                    delta_t = delta_t + rbf_delta[:, :3]
                    delta_r = delta_r + rbf_delta[:, 3:6]

                if state.enable_twist_swing:
                    delta_r = self.twist_swing_layer(delta_r)
                world_mats = forward_kinematics(lt_t + delta_t, lr_pose_base, skel.parent_indices, pose_rotations_xyz=delta_r)
                sw_t = torch.tensor(skin_w, dtype=torch.float32, device=dev)
                out_verts = lbs(neutral_v, sw_t, world_mats, inv_bind).cpu().numpy()
                world_mats_np = world_mats.cpu().numpy()
                world_j_posed = world_mats_np[:, :3, 3]
            else:
                world_mats_np = bind_mats.cpu().numpy()
                world_j_posed = world_j

        est_sem = self.semantic_map.predict_semantics(global_hat) if self.semantic_map else {}

        return {
            "vertices": out_verts,
            "neutral_vertices": neutral_np,
            "local_translations": local_t,
            "local_rotations_xyz": local_r,
            "world_joints": world_j_posed,
            "neutral_world_joints": world_j,
            "world_matrices": world_mats_np,
            "skin_weights": skin_w,
            "rbf_joint_matrix": rbf_mat,
            "measurements": meas,
            "estimated_semantics": est_sem,
            "global_hat": global_hat,
        }

    def _eval_measurement_and_jacobian_sym(
        self,
        curr_v: np.ndarray,
        raw_controls: np.ndarray,
        spec: MeasurementContourSpec,
        sym_eval_mat: np.ndarray,   # (3V, N_sym)
        sym_to_raw_mat: np.ndarray,  # (N_raw, N_sym)
        v_map: Optional[Dict[int, int]] = None,
    ) -> Tuple[float, np.ndarray]:
        """Exact analytical (value, dValue/dSymControls) mirroring BodyShapeEditor.cpp L6115-6142."""
        N_sym = sym_eval_mat.shape[1]
        kind = spec.kind.lower()

        if kind in ("height", "axis"):
            ax = spec.axis
            if len(spec.vertex_indices) >= 2:
                v_lo, v_hi = spec.vertex_indices[0], spec.vertex_indices[1]
                p_lo = curr_v[v_map[v_lo] if v_map is not None else v_lo]
                p_hi = curr_v[v_map[v_hi] if v_map is not None else v_hi]
            else:
                v_lo = int(np.argmin(curr_v[:, ax]))
                v_hi = int(np.argmax(curr_v[:, ax]))
                p_lo = curr_v[v_lo]
                p_hi = curr_v[v_hi]
            val = float(p_hi[ax] - p_lo[ax])
            jac = sym_eval_mat[3 * v_hi + ax] - sym_eval_mat[3 * v_lo + ax]
            return val, jac.astype(np.float64)

        if kind == "circumference":
            pts = _eval_contour_points_np(curr_v, spec, v_map=v_map)
            if pts is None or len(pts) < 3:
                return 0.0, np.zeros(N_sym, dtype=np.float64)
            nxt = np.roll(pts, -1, axis=0)
            diff = nxt - pts  # (K, 3)
            seg_len = np.linalg.norm(diff, axis=1)  # (K,)
            val = float(seg_len.sum())
            u = diff / np.maximum(seg_len[:, None], 1e-8)  # (K, 3)
            grad_p = np.roll(u, 1, axis=0) - u  # (K, 3)
            jac = np.zeros(N_sym, dtype=np.float64)
            if spec.edge_samples:
                for k, (va, vb, alpha) in enumerate(spec.edge_samples):
                    om = 1.0 - float(alpha)
                    a = float(alpha)
                    for c in range(3):
                        gc = grad_p[k, c]
                        if gc != 0.0:
                            jac += gc * (a * sym_eval_mat[3 * va + c] + om * sym_eval_mat[3 * vb + c])
            else:
                for k, vi in enumerate(spec.vertex_indices):
                    jac += grad_p[k, 0] * sym_eval_mat[3 * vi + 0]
                    jac += grad_p[k, 1] * sym_eval_mat[3 * vi + 1]
                    jac += grad_p[k, 2] * sym_eval_mat[3 * vi + 2]
            return val, jac

        if kind in ("indexed_line", "sampled_line", "distance"):
            pts = _eval_contour_points_np(curr_v, spec, v_map=v_map)
            if pts is None or len(pts) < 2:
                return 0.0, np.zeros(N_sym, dtype=np.float64)
            diff = pts[1:] - pts[:-1]  # (K-1, 3)
            seg_len = np.linalg.norm(diff, axis=1)
            val = float(seg_len.sum())
            u = diff / np.maximum(seg_len[:, None], 1e-8)  # (K-1, 3)
            grad_p = np.zeros_like(pts)
            grad_p[:-1] -= u
            grad_p[1:] += u
            jac = np.zeros(N_sym, dtype=np.float64)
            if spec.triangle_samples:
                for grad, (ids, weights) in zip(grad_p, spec.triangle_samples):
                    for vi, weight in zip(ids, weights):
                        jac += weight * (grad @ sym_eval_mat[3 * vi:3 * vi + 3])
            elif spec.edge_samples:
                for k, (va, vb, alpha) in enumerate(spec.edge_samples):
                    om = 1.0 - float(alpha)
                    a = float(alpha)
                    for c in range(3):
                        gc = grad_p[k, c]
                        if gc != 0.0:
                            jac += gc * (a * sym_eval_mat[3 * va + c] + om * sym_eval_mat[3 * vb + c])
            else:
                for k, vi in enumerate(spec.vertex_indices):
                    jac += grad_p[k, 0] * sym_eval_mat[3 * vi + 0]
                    jac += grad_p[k, 1] * sym_eval_mat[3 * vi + 1]
                    jac += grad_p[k, 2] * sym_eval_mat[3 * vi + 2]
            return val, jac

        if kind == "semantic":
            if not spec.semantic_weights:
                return float(spec.semantic_bias), np.zeros(N_sym, dtype=np.float64)
            w = np.asarray(spec.semantic_weights, dtype=np.float64)
            n = min(w.size, raw_controls.size)
            val = float(spec.semantic_bias + float(np.dot(raw_controls[:n], w[:n])))
            jac = w[:n] @ sym_to_raw_mat[:n, :].astype(np.float64)
            return val, jac

        raise ValueError(f"Unsupported measurement kind: {spec.kind}")

    def solve_measurements(
        self,
        state: BodyState,
        prior_weight: Optional[float] = None,
        steps: int = 3,
        lr: float = 0.06,
        return_measurements: bool = True,
    ) -> Dict[str, float]:
        """Staged Gauss-Newton on symmetric controls, using the model's region groups."""
        if not state.measurement_targets:
            return self.evaluate_state(state, evaluate_pose=False)["measurements"]

        # Resolve measurement names & aliases (e.g. "Bust" -> "Chest", case-insensitive)
        spec_map: Dict[str, MeasurementContourSpec] = {}
        for m in self.archetype.measurements:
            spec_map[m.name] = m
            spec_map[m.name.lower()] = m
            if m.alias:
                spec_map[m.alias] = m
                spec_map[m.alias.lower()] = m

        is_mhr = self.archetype.name.startswith("meta_mhr")
        active_pairs: List[Tuple[MeasurementContourSpec, float]] = []
        seen_names: set = set()
        for k, v in state.measurement_targets.items():
            m = spec_map.get(k) or spec_map.get(k.lower())
            if m is not None and m.name not in seen_names:
                val_f = float(v)
                # Humanoit applies metric ranges in the editor, including scale and unlock.
                if not is_mhr or m.kind.lower() == "semantic":
                    if m.min_value is not None:
                        val_f = max(val_f, float(m.min_value))
                    if m.max_value is not None:
                        val_f = min(val_f, float(m.max_value))
                active_pairs.append((m, val_f))
                seen_names.add(m.name)
        if not active_pairs:
            return self.evaluate_state(state, evaluate_pose=False)["measurements"]

        # Optional editor mode adds a height target before the standard solve.
        if state.fat_mode == "stable" and "Fat" in seen_names and "Height" not in seen_names and "Height" in spec_map:
            current = self.evaluate_fast_interactive(state, evaluate_pose=False, compute_measurements=True)
            active_pairs.append((spec_map["Height"], current["measurements"]["Height"]))

        if prior_weight is None:
            prior_weight = 1.0 if is_mhr else 0.08
        semantic_weight = 10.0 if is_mhr else 25.0
        # Fast-path fallback for legacy v2 non-hierarchical models
        if not self.hierarchical_mode:
            return self._solve_measurements_legacy_v2(state, active_pairs, prior_weight, max(steps, 60), lr)

        sc = float(state.uniform_scale)
        if is_mhr and sc not in (0.0, 1.0):
            # UE stores metric targets in model space. Scaling the Jacobian would
            # also change the measurement penalty relative to the shape prior.
            active_pairs = [(m, t if m.kind.lower() == "semantic" else t / sc) for m, t in active_pairs]
            sc = 1.0

        K_g = self.num_global_modes
        N_rj = self.num_raw_joint_controls
        N_raw = self.num_raw_controls
        N_gui = K_g + N_raw
        V = self._mean_v_np.shape[0]

        # Cached per-symmetry-mode solver matrices (avoids rebuilding M_s2r / GtG_prior on every drag frame!)
        if not hasattr(self, "_solve_cache"):
            self._solve_cache: Dict[bool, Dict[str, object]] = {}
        sym_key = bool(state.symmetric)
        if sym_key not in self._solve_cache:
            if sym_key:
                M_s2g = self.sym_to_gui_matrix
                M_g2s = self.gui_to_sym_matrix
                M_symEval = self.symmetric_vertex_eval_matrix
                sym_to_regions = self._sym_to_regions
            else:
                M_s2g = np.eye(N_gui, dtype=np.float32)
                M_g2s = np.eye(N_gui, dtype=np.float32)
                M_symEval = self.identity_vertex_eval_matrix @ self.gui_to_raw_full
                sym_to_regions = [{"global"} for _ in range(K_g)] + [
                    {rname, f"joint_{rname}"} if i < N_rj else {rname}
                    for controls in (self.skeleton_pca_controls, self.shape_pca_controls)
                    for rname in self.region_names
                    for i in controls.get(rname, [])
                ]
            M_g2r = self.gui_to_raw_full
            M_s2r = (M_g2r @ M_s2g).astype(np.float32)
            M_s2g_f64 = M_s2g.astype(np.float64)
            M_s2r_f64 = M_s2r.astype(np.float64)

            gwm_diag = np.ones(N_gui, dtype=np.float64)
            gwm_diag[:K_g] = 0.33
            G_sym = gwm_diag[:, None] * M_s2g_f64
            GtG_prior = G_sym.T @ G_sym

            self._solve_cache[sym_key] = {
                "M_s2g": M_s2g, "M_g2s": M_g2s, "M_symEval": M_symEval, "sym_to_regions": sym_to_regions,
                "M_s2r": M_s2r, "M_s2g_f64": M_s2g_f64, "M_s2r_f64": M_s2r_f64,
                "gwm_diag": gwm_diag, "G_sym": G_sym, "GtG_prior": GtG_prior,
            }

        scache = self._solve_cache[sym_key]
        M_s2g = scache["M_s2g"]
        M_g2s = scache["M_g2s"]
        M_symEval = scache["M_symEval"]
        sym_to_regions = scache["sym_to_regions"]
        M_s2r = scache["M_s2r"]
        M_s2g_f64 = scache["M_s2g_f64"]
        M_s2r_f64 = scache["M_s2r_f64"]
        gwm_diag = scache["gwm_diag"]
        G_sym = scache["G_sym"]
        GtG_prior = scache["GtG_prior"]
        N_sym = M_s2g.shape[1]

        # 1) GUI -> Symmetric initialization (mirrors BodyShapeEditor.cpp L6021)
        gui_init = self.state_to_gui_vector(state)
        gui_prior = np.zeros(N_gui, dtype=np.float64)  # neutral anatomical prior = 0
        sym = (M_g2s @ gui_init).astype(np.float64)

        # Group active constraints by MetaHuman solve_hierarchy stage
        stages_map: Dict[int, List[Tuple[MeasurementContourSpec, float]]] = {}
        for m_spec, t_val in active_pairs:
            stages_map.setdefault(int(m_spec.solve_stage), []).append((m_spec, t_val))

        stage_regions = {}
        if is_mhr:
            for spec in self.archetype.measurements:
                stage_regions.setdefault(spec.solve_stage, set()).update(spec.solve_regions)
            # Structural and surface channels are separate entries in the hierarchy.
            sym_to_regions = [{tag for tag in tags if tag.startswith("joint_")} or tags
                              for tags in sym_to_regions]
            local_regions = set().union(*sym_to_regions) - {"global"}
        ordered_stages = sorted(set(stages_map) | set(stage_regions))
        if not is_mhr and 0 not in ordered_stages:
            ordered_stages.insert(0, 0)

        involved_pairs: List[Tuple[MeasurementContourSpec, float]] = []
        gn_iters = 2 if is_mhr else max(1, min(int(steps), 6))
        M_symEval_eff = (M_symEval * sc).astype(np.float32) if abs(sc - 1.0) > 1e-6 else M_symEval

        # With fixed bind rotations, only rows of the linear vertex map used
        # by the active measurements are needed. Posed edits use the full rig.
        needs_full_mesh = (
            (state.conformed_pose_rotations_xyz is not None and 1.0 - float(state.pose_blend) > 1e-4)
            or (state.body_attribute or "both").lower() != "both"
            or any(m.kind.lower() in ("height", "axis") and len(m.vertex_indices) < 2
                   for m, _ in active_pairs)
        )
        if not needs_full_mesh:
            v_set: set = set()
            contours = [m for m, _ in active_pairs]
            for m_spec in contours:
                if m_spec.triangle_samples:
                    for ids, _ in m_spec.triangle_samples:
                        v_set.update(ids)
                elif m_spec.edge_samples:
                    for va, vb, _ in m_spec.edge_samples:
                        v_set.add(int(va))
                        v_set.add(int(vb))
                else:
                    for vi in m_spec.vertex_indices:
                        v_set.add(int(vi))
            unique_v = sorted(v_set)
            v_map: Optional[Dict[int, int]] = {vi: k for k, vi in enumerate(unique_v)}
            row_idx = (3 * np.asarray(unique_v, dtype=int)[:, None] + np.arange(3)).ravel()
            vertex_map = M_symEval_eff[row_idx]
            mean_v_sub = self._mean_v_np[unique_v] * sc
            if state.vertex_deltas is not None and state.vertex_delta_scale != 0:
                mean_v_sub += state.vertex_deltas[unique_v] * (state.vertex_delta_scale * sc)
            tmp_state = None
        else:
            v_map = None
            tmp_state = state.clone()
            tmp_state.uniform_scale = sc

        for stage_id in ordered_stages:
            stage_items = stages_map.get(stage_id, [])
            involved_pairs.extend(stage_items)
            if is_mhr:
                stage_active_pairs = involved_pairs
                unlock_regions = stage_regions[stage_id]
            elif stage_id == 0 and not stage_items:
                stage_active_pairs = active_pairs
                unlock_regions = {"global"}
            else:
                stage_active_pairs = involved_pairs
                unlock_regions = set()
                _region_aliases = {
                    "abdomen_waist": "spine_03", "joint_abdomen_waist": "joint_spine_03",
                    "chest": "spine_04", "joint_chest": "joint_spine_04",
                    "glutes": "gluteus", "joint_glutes": "joint_gluteus",
                    "neck": "neck_01", "joint_neck": "joint_neck_01",
                    "upperarm_l": "bicep_l", "upperarm_r": "bicep_r",
                    "joint_upperarm_l": "joint_bicep_l", "joint_upperarm_r": "joint_bicep_r",
                }
                for m_spec, _ in stage_items:
                    if m_spec.solve_regions:
                        for sr in m_spec.solve_regions:
                            unlock_regions.add(sr)
                            if sr in _region_aliases:
                                unlock_regions.add(_region_aliases[sr])
                    else:
                        unlock_regions.add("global")
                if stage_id == 0:
                    unlock_regions.add("global")

            used_mask = np.array(
                [bool(rtags & unlock_regions) for rtags in sym_to_regions],
                dtype=bool,
            )
            # UE uses all controls when a hierarchy entry (including "global")
            # has no local shape or joint group.
            if is_mhr and not unlock_regions.issubset(local_regions):
                used_mask[:] = True
            elif not np.any(used_mask):
                used_mask[:] = True

            for _ in range(gn_iters):
                gui_cur = M_s2g_f64 @ sym
                if not needs_full_mesh:
                    raw_cur = (M_s2r_f64 @ sym).astype(np.float32)
                    curr_v = mean_v_sub + (vertex_map @ sym).reshape(-1, 3)
                else:
                    assert tmp_state is not None
                    self.gui_vector_to_state(tmp_state, gui_cur.astype(np.float32))
                    curr_v, _, _, _, raw_cur = self._eval_hierarchical_neutral(tmp_state)

                # Assemble SPD Gauss-Newton normal equations: AtA * dx = Atb (mirrors L6098-6164)
                AtA = float(prior_weight) * GtG_prior.copy()
                Atb = float(prior_weight) * (G_sym.T @ (gwm_diag * (gui_prior - gui_cur)))

                for m_spec, t_val in stage_active_pairs:
                    pred_v, jac = self._eval_measurement_and_jacobian_sym(
                        curr_v, raw_cur.astype(np.float32), m_spec, M_symEval_eff, M_s2r, v_map=v_map
                    )
                    # Studio works in metres. Convert geometric residuals and derivatives to cm.
                    w_m = semantic_weight if m_spec.kind.lower() == "semantic" else 1e4
                    AtA += w_m * np.outer(jac, jac)
                    Atb += w_m * (t_val - pred_v) * jac

                # Solve strictly over active `used_mask` submatrix via LAPACK Cholesky (~0.05-0.4 ms vs 70+ ms numpy BLAS!)
                active_idx = np.flatnonzero(used_mask)
                AtA_sub = AtA[np.ix_(active_idx, active_idx)]
                AtA_sub[np.arange(len(active_idx)), np.arange(len(active_idx))] += 1e-2
                Atb_sub = Atb[active_idx]
                try:
                    c_fac, low = scipy.linalg.cho_factor(AtA_sub, lower=True, check_finite=False)
                    dx_sub = scipy.linalg.cho_solve((c_fac, low), Atb_sub, check_finite=False)
                except np.linalg.LinAlgError:
                    dx_sub = np.linalg.lstsq(AtA_sub, Atb_sub, rcond=None)[0]

                sym[active_idx] += dx_sub

        # 5) Exact 3-layer write-back: Symmetric -> GUI -> Raw -> PCA Delta (mirrors L6168-6190)
        gui_final = (M_s2g_f64 @ sym).astype(np.float32)
        if not np.all(np.isfinite(gui_final)):
            gui_final = gui_init

        if is_mhr:
            # BodyShapeEditor::Solve and UpdateGuiFromRawControls.
            raw = self.gui_to_raw_full @ gui_final
            center, radius = raw.mean(), 2 * raw.std()
            for i, name in enumerate(self.raw_control_names):
                if name.startswith(("local_groin", "local_pelvis_0")):
                    raw[i] = np.clip(raw[i], center - radius, center + radius)
            gui_final[:K_g] = self._r2g_np @ raw
            gui_final[K_g:] = raw - self._g2r_np @ gui_final[:K_g]
        self.gui_vector_to_state(state, gui_final)

        if self.semantic_map is not None:
            _, g_hat = self.compose_raw_controls_np(state)
            state.semantic_values = self.semantic_map.predict_semantics(g_hat)
        if not return_measurements:
            return {}
        return self.evaluate_fast_interactive(state, evaluate_pose=False)["measurements"]

    def _solve_measurements_legacy_v2(
        self,
        state: BodyState,
        active_specs: List[Tuple[MeasurementContourSpec, float]],
        prior_weight: float,
        steps: int,
        lr: float,
    ) -> Dict[str, float]:
        """Fallback Adam solver for legacy v2 non-hierarchical BodyModels."""
        dev = self.mean_vertices.device
        g_std = torch.tensor(np.maximum(self.global_stds, 1e-4), dtype=torch.float32, device=dev)
        z_g = torch.tensor(
            np.clip(state.global_coeffs / np.maximum(self.global_stds, 1e-4), -2.5, 2.5),
            dtype=torch.float32,
            device=dev,
            requires_grad=True,
        )
        opt = torch.optim.Adam([z_g], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            g_cur = torch.clamp(z_g, -2.5, 2.5) * g_std
            verts = self.evaluate_neutral_vertices_torch(g_cur, {}, state.uniform_scale)
            loss_meas = torch.tensor(0.0, device=dev)
            for m_spec, target_val in active_specs:
                pred = compute_measurement(verts, m_spec)
                loss_meas = loss_meas + ((pred - target_val) / max(abs(target_val), 1e-3)) ** 2
            loss = loss_meas * 800.0 + prior_weight * 0.33 * torch.sum(z_g ** 2)
            loss.backward()
            opt.step()
            with torch.no_grad():
                z_g.clamp_(-2.5, 2.5)
        with torch.no_grad():
            state.global_coeffs = (z_g * g_std).detach().cpu().numpy().astype(np.float32)
        return self.evaluate_state(state, evaluate_pose=False)["measurements"]

    def build_character_rig(self, state: BodyState) -> OpenRigLogic:
        """Regenerate a standalone animatable OpenRigLogic for this body character."""
        ev = self.evaluate_state(state, evaluate_pose=False)
        skel = self.archetype.skeleton
        from .specs import SkeletonSpec, RigSchema

        new_skel = SkeletonSpec(
            joint_names=list(skel.joint_names),
            parent_indices=list(skel.parent_indices),
            rest_local_translations=ev["local_translations"],
            rest_local_rotations_xyz=ev["local_rotations_xyz"],
            core_joint_indices=list(skel.core_joint_indices),
            surface_joint_vertex_map=dict(skel.surface_joint_vertex_map),
            dependent_joint_indices=list(skel.dependent_joint_indices),
            aim_vertex_targets=dict(skel.aim_vertex_targets),
            aim_joint_targets=dict(skel.aim_joint_targets),
        )
        schema = self.archetype.rig_schema or RigSchema()
        # Mirrors UE 5.9 BodyShapeEditor::ShiftRBFTargetsToPosedNeutral (L6193-6260):
        # When keeping a custom conformed neutral stance (pose_blend < 1), shift RBF target quaternions
        # by conj(q_custom) * q_target so animation starts cleanly at 0 in the custom conformed stance!
        if (
            state.conformed_pose_rotations_xyz is not None
            and (1.0 - float(state.pose_blend)) > 1e-4
            and schema.rbf_solvers
        ):
            from .skinning import _quat_mul
            stance_r = torch.tensor(
                state.conformed_pose_rotations_xyz * (1.0 - float(np.clip(state.pose_blend, 0.0, 1.0))),
                dtype=torch.float32,
            )
            q_custom = matrix_to_quaternion(euler_xyz_to_matrix(stance_r))  # (J, 4) xyzw
            q_inv = q_custom.clone()
            q_inv[:, :3] = -q_inv[:, :3]
            shifted_solvers: List[RBFSolverSpec] = []
            for s_rbf in schema.rbf_solvers:
                tq = torch.tensor(s_rbf.target_quaternions, dtype=torch.float32)  # (P, D, 4)
                tq_new = tq.clone()
                for d_i, j_idx in enumerate(s_rbf.driver_joint_indices):
                    tq_new[:, d_i, :] = _quat_mul(q_inv[j_idx].unsqueeze(0).expand(tq.shape[0], -1), tq[:, d_i, :])
                shifted_solvers.append(
                    RBFSolverSpec(
                        name=s_rbf.name,
                        driver_joint_indices=list(s_rbf.driver_joint_indices),
                        pose_names=list(s_rbf.pose_names),
                        target_quaternions=tq_new.numpy().astype(np.float32),
                        pose_control_indices=list(s_rbf.pose_control_indices),
                        radius=s_rbf.radius,
                        kernel=s_rbf.kernel,
                        solver_type=s_rbf.solver_type,
                        automatic_radius=s_rbf.automatic_radius,
                    )
                )
            schema = RigSchema.from_dict(schema.to_dict())
            schema.rbf_solvers = shifted_solvers

        J = new_skel.num_joints
        dof = schema.dof_per_joint
        C = schema.num_total_controls
        joint_mat = np.zeros((J * dof, C), dtype=np.float32)
        if schema.num_rbf_controls > 0 and ev["rbf_joint_matrix"].size > 0:
            rbf_start = C - schema.num_rbf_controls
            joint_mat[:, rbf_start:] = ev["rbf_joint_matrix"]

        return OpenRigLogic(
            neutral_vertices=ev["neutral_vertices"],
            faces=self.archetype.faces,
            skeleton=new_skel,
            skin_weights=ev["skin_weights"],
            schema=schema,
            joint_matrix=joint_mat,
            blendshape_matrix=np.zeros((self.archetype.num_vertices * 3, C), dtype=np.float32),
        )

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.archetype.save(out / "archetype")
        self.joint_estimator.save(out / "joint_estimator.json")
        if self.skin_pca is not None:
            self.skin_pca.save(out / "skin_model.npz")
        if self.rbf_pca is not None:
            self.rbf_pca.save(out / "rbf_model.npz")
        if self.semantic_map is not None:
            self.semantic_map.save(out / "semantic_map.npz")

        meta = {
            "schema_version": "3.0" if self.hierarchical_mode else "2.0",
            "hierarchical_mode": self.hierarchical_mode,
            "region_names": self.region_names,
            "region_to_joints": self.region_to_joints,
            "raw_control_names": self.raw_control_names,
            "gui_control_names": self.gui_control_names,
            "has_skin_pca": self.skin_pca is not None,
            "has_rbf_pca": self.rbf_pca is not None,
            "has_semantic_map": self.semantic_map is not None,
        }
        (out / "body_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        arrays = {
            "mean_vertices": self.mean_vertices.detach().cpu().numpy(),
            "global_basis": self.global_basis.detach().cpu().numpy(),
            "global_stds": self.global_stds,
        }
        for idx, rname in enumerate(self.region_names):
            arrays[f"region_basis_{idx}"] = getattr(self, f"region_basis_{idx}").detach().cpu().numpy()
            arrays[f"region_stds_{idx}"] = self.regional_stds[rname]

        if self.hierarchical_mode:
            arrays["mean_local_translations"] = self._mean_lt_np
            arrays["gui_to_raw_global"] = self._g2r_np
            arrays["raw_to_global_solve"] = self._r2g_np
            J = self.archetype.skeleton.num_joints
            for idx, rname in enumerate(self.region_names):
                j_idxs = self.skeleton_pca_controls.get(rname, [])
                jb = self._jm_np[:, j_idxs] if j_idxs else np.zeros((J * 3, 0), dtype=np.float32)
                arrays[f"region_joint_basis_{idx}"] = jb
                arrays[f"region_joint_stds_{idx}"] = self.regional_joint_stds.get(rname, np.zeros((0,), dtype=np.float32))

        np.savez_compressed(out / "body_pca.npz", **arrays)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> "BodyModel":
        in_dir = Path(directory)
        archetype = ArchetypeSpec.load(in_dir / "archetype")
        je = JointEstimator.load(in_dir / "joint_estimator.json")
        meta = json.loads((in_dir / "body_model_meta.json").read_text(encoding="utf-8"))
        arr = np.load(in_dir / "body_pca.npz")

        skin_pca = SparseMatrixPCA.load(in_dir / "skin_model.npz") if meta.get("has_skin_pca") else None
        rbf_pca = SparseMatrixPCA.load(in_dir / "rbf_model.npz") if meta.get("has_rbf_pca") else None
        sem_map = SemanticRegressor.load(in_dir / "semantic_map.npz") if meta.get("has_semantic_map") else None

        reg_bases = {}
        reg_stds = {}
        for idx, rname in enumerate(meta["region_names"]):
            reg_bases[rname] = arr[f"region_basis_{idx}"].astype(np.float32)
            reg_stds[rname] = arr[f"region_stds_{idx}"].astype(np.float32)

        hier = bool(meta.get("hierarchical_mode", False))
        kwargs = {}
        if hier:
            reg_j_bases = {}
            reg_j_stds = {}
            for idx, rname in enumerate(meta["region_names"]):
                reg_j_bases[rname] = arr[f"region_joint_basis_{idx}"].astype(np.float32)
                reg_j_stds[rname] = arr[f"region_joint_stds_{idx}"].astype(np.float32)
            kwargs = dict(
                mean_local_translations=arr["mean_local_translations"].astype(np.float32),
                regional_joint_bases=reg_j_bases,
                regional_joint_stds=reg_j_stds,
                region_to_joints=meta.get("region_to_joints", {}),
                gui_to_raw_global=arr["gui_to_raw_global"].astype(np.float32),
                raw_to_global_solve=arr["raw_to_global_solve"].astype(np.float32),
                raw_control_names=meta.get("raw_control_names"),
                gui_control_names=meta.get("gui_control_names"),
            )

        return cls(
            archetype=archetype,
            mean_vertices=arr["mean_vertices"].astype(np.float32),
            global_vertex_basis=arr["global_basis"].astype(np.float32),
            regional_vertex_bases=reg_bases,
            joint_estimator=je,
            skin_pca=skin_pca,
            rbf_pca=rbf_pca,
            semantic_map=sem_map,
            global_stds=arr["global_stds"].astype(np.float32),
            regional_stds=reg_stds,
            **kwargs,
        )
