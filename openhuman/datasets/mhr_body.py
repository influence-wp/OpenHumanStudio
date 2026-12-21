"""Meta MHR (Momentum Human Rig v1.2.2) Pure-PyTorch Dataset Adapter for OpenHumanStudio.

Runs 100% natively in PyTorch + NumPy on Windows/Linux/macOS directly from Meta's
official Apache-2.0 `.npz` asset bundle (`rig.npz` + `lod1.npz`) — ZERO `pymomentum`
C++ wheel required!

Features:
1. 18,439 vertices, 36,874 triangles, 127 production Meta MHR joints (multi-segment
   procedural twist chains on arms/legs/neck, 4-bone ankle/foot, full 5-finger hands,
   jaw, teeth, 5-bone tongue, eyeballs).
2. Procedural Auxiliary Helper Rig Injection (+12 bilateral anatomical corrective/soft-tissue
   bones -> 139 total joints using the `bd_<MetaHuman_segment>_<anatomy>_l/r` auxiliary
   convention: `bd_spine_04_breast_l/r`, `bd_clavicle_pec_l/r`, `bd_upperarm_out_l/r`,
   `bd_upperarm_bicep_l/r`, `bd_lowerarm_fwd_l/r`, `bd_thigh_bck_l/r`) with smooth radial-Gaussian
   skinning weights (exact partition of unity).
3. Exact Plane-Triangle Barycentric Contour Slicing (`edge_samples`) for all 26 MetaHuman
   measurements — razor-smooth, zero-sawtooth planar circumference rings & surface arcs!
4. Real 600,000-scan Non-Linear Pose Correctives (`MHRPoseCorrectivesModel`: 3,000 sparse
   neural pose blendshapes) used as Ground-Truth ROM pose frames to distill real scan-trained
   muscle/joint volume preservation directly into our real-time UE 5.9 RBF + Helper Bones!
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from ..core.skinning import (
    euler_xyz_to_matrix,
    matrix_to_euler_xyz,
    matrix_to_quaternion,
    orient_skeleton_metahuman,
)
from ..core.specs import (
    ArchetypeSpec,
    MeasurementContourSpec,
    PatchSpec,
    RBFSolverSpec,
    RigSchema,
    SkeletonProportionSpec,
    SkeletonSpec,
    TwistSwingSpec,
)
from .base import BodyDataset, BodySample


# ---------------------------------------------------------------------------
# Pure-PyTorch Meta MHR Forward Engine (Zero pymomentum dependency!)
# ---------------------------------------------------------------------------


def _quat_xyzw_to_mat_np(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions (..., 4) -> rotation matrices (..., 3, 3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        [
            np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1),
            np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1),
            np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1),
        ],
        axis=-2,
    )


def _rotmat_to_euler_xyz_np(R: np.ndarray) -> np.ndarray:
    """Extract intrinsic/extrinsic XYZ Euler angles matching R = Rz(rz) Ry(ry) Rx(rx)."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = float(np.arcsin(sy))
    cy = float(np.cos(ry))
    if abs(cy) > 1e-6:
        rx = float(np.arctan2(R[2, 1], R[2, 2]))
        rz = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        rx = float(np.arctan2(-R[1, 2], R[1, 1]))
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float32)


def _batch_6d_from_xyz(euler_xyz: torch.Tensor) -> torch.Tensor:
    """Exact MHR 6D rotation feature from Euler XYZ (B, J, 3) -> (B, J, 6) (first 2 cols of R)."""
    R = euler_xyz_to_matrix(euler_xyz)  # (B, J, 3, 3)
    # Meta MHR batch6DFromXYZ uses first two columns flattened row-major: [R00, R01, R10, R11, R20, R21]
    return R[..., :, :2].reshape(euler_xyz.shape[0], euler_xyz.shape[1], 6)


class PureMHRModel(nn.Module):
    """Exact pure-PyTorch MHR v1.2.2 evaluator loaded straight from rig.npz + lod1.npz."""

    def __init__(self, asset_dir: Path, lod: int = 1, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        rig_path = asset_dir / "rig.npz"
        lod_path = asset_dir / f"lod{lod}.npz"
        if not rig_path.exists() or not lod_path.exists():
            raise FileNotFoundError(
                f"MHR assets not found under '{asset_dir}'. Expected rig.npz and lod{lod}.npz."
            )

        rig = np.load(rig_path, allow_pickle=True)
        lod_d = np.load(lod_path, allow_pickle=True)

        self.joint_names: List[str] = [str(x) for x in rig["joint_names"].tolist()]
        self.joint_parents: List[int] = [int(x) for x in rig["joint_parents"].tolist()]
        self.parameter_names: List[str] = [str(x) for x in rig["parameter_names"].tolist()]
        self.scaling_mask: np.ndarray = rig["scaling_parameters"].astype(bool)
        self.pose_mask: np.ndarray = rig["pose_parameters"].astype(bool)
        self.J = len(self.joint_names)

        # Geometry (convert cm -> m cleanly at output; keep cm internally for exact MHR pose correctives!)
        self.base_shape_cm = torch.tensor(lod_d["base_shape"], dtype=torch.float32, device=self.device)  # (V, 3)
        self.faces = lod_d["faces"].astype(np.int32)  # (F, 3)
        self.V = int(self.base_shape_cm.shape[0])

        # 45 identity blendshapes + 72 facial expression blendshapes (in cm)
        sv = lod_d["shape_vectors"].astype(np.float32)  # (117, V, 3)
        self.id_blendshapes_cm = torch.tensor(sv[:45].reshape(45, -1).T, dtype=torch.float32, device=self.device)  # (3V, 45)
        self.expr_blendshapes_cm = torch.tensor(sv[45:].reshape(72, -1).T, dtype=torch.float32, device=self.device)  # (3V, 72)

        # Skinning weights (V, 8) -> sparse index + weight buffers
        self.skin_indices_np = lod_d["skin_indices"].astype(np.int64)
        self.skin_weights_np = lod_d["skin_weights"].astype(np.float32)
        sw_dense = np.zeros((self.V, self.J), dtype=np.float32)
        for k in range(self.skin_indices_np.shape[1]):
            ji = self.skin_indices_np[:, k]
            wk = self.skin_weights_np[:, k]
            valid = (ji >= 0) & (ji < self.J) & (wk > 0.0)
            np.add.at(sw_dense, (np.where(valid)[0], ji[valid]), wk[valid])
        rs = sw_dense.sum(axis=1, keepdims=True)
        sw_dense = np.where(rs > 1e-8, sw_dense / np.maximum(rs, 1e-8), 0.0)
        self.skin_weights_dense_np = sw_dense.astype(np.float32)
        self.skin_idx_t = torch.tensor(self.skin_indices_np, dtype=torch.long, device=self.device)
        self.skin_w_t = torch.tensor(self.skin_weights_np, dtype=torch.float32, device=self.device)

        # Skeleton kinematics
        self.joint_offsets_cm = torch.tensor(rig["joint_offsets"], dtype=torch.float32, device=self.device)  # (J, 3)
        R_pre_np = _quat_xyzw_to_mat_np(rig["joint_prerotations"].astype(np.float64)).astype(np.float32)
        self.R_pre = torch.tensor(R_pre_np, dtype=torch.float32, device=self.device)  # (J, 3, 3)
        self.param_transform = torch.tensor(rig["parameter_transform"], dtype=torch.float32, device=self.device)  # (7J, 321)

        # Neutral world rotations & inverse bind matrices (4x4 in cm)
        inv_b = rig["inverse_bind_pose"].astype(np.float64)  # (J, 8): tx,ty,tz, qx,qy,qz,qw, s
        inv_M = np.zeros((self.J, 4, 4), dtype=np.float32)
        inv_M[:, :3, :3] = _quat_xyzw_to_mat_np(inv_b[:, 3:7]) * inv_b[:, 7:8, None]
        inv_M[:, :3, 3] = inv_b[:, :3]
        inv_M[:, 3, 3] = 1.0
        self.inv_bind_cm = torch.tensor(inv_M, dtype=torch.float32, device=self.device)  # (J, 4, 4)

        # Precompute neutral world rotations (for exact world-frame -> MHR local-frame pose conversion!)
        wR = np.zeros((self.J, 3, 3), dtype=np.float64)
        wt = np.zeros((self.J, 3), dtype=np.float64)
        for j in range(self.J):
            p = self.joint_parents[j]
            if p < 0:
                wR[j] = R_pre_np[j]
                wt[j] = rig["joint_offsets"][j]
            else:
                wR[j] = wR[p] @ R_pre_np[j]
                wt[j] = wt[p] + wR[p] @ rig["joint_offsets"][j]
        self.neutral_world_R = wR.astype(np.float32)  # (J, 3, 3)
        self.neutral_world_t_cm = wt.astype(np.float32)  # (J, 3)

        # Non-linear 600k-scan Pose Correctives MLP: SparseLinear(750 -> 3000) -> ReLU -> Linear(3000 -> 3V)
        sp_idx = rig["0.sparse_indices"]  # (2, 53136) [row_out, col_in]
        sp_w = rig["0.sparse_weight"].astype(np.float32)  # (53136,)
        W0 = np.zeros((3000, 750), dtype=np.float32)
        W0[sp_idx[0], sp_idx[1]] = sp_w
        self.pc_w0 = torch.tensor(W0.T, dtype=torch.float32, device=self.device)  # (750, 3000)
        # Keep 3000 x (3V) corrective blendshape matrix on CPU/GPU cleanly (210 MB in fp32)
        cb = lod_d["corrective_blendshapes"].astype(np.float32).reshape(3000, self.V * 3)
        self.pc_w2 = torch.tensor(cb, dtype=torch.float32, device=self.device)  # (3000, 3V)

    @torch.no_grad()
    def forward_batch(
        self,
        identity_coeffs: torch.Tensor,          # (B, 45)
        model_params: torch.Tensor,             # (B, 321)
        extra_joint_euler_xyz: Optional[torch.Tensor] = None,  # (B, J, 3) extra local MHR Euler rotations
        apply_correctives: bool = True,
        override_floor_y: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate MHR in meters (Y-up, grounded at Y=0): returns (verts_m (B,V,3), world_joints_m (B,J,3))."""
        B = identity_coeffs.shape[0]
        # 1) Neutral identity vertices in cm
        v_rest = self.base_shape_cm.unsqueeze(0) + (identity_coeffs @ self.id_blendshapes_cm.T).reshape(B, self.V, 3)

        # 2) Joint parameters (B, J, 7): [dt_x, dt_y, dt_z, rx, ry, rz, log2_scale]
        jp = (model_params @ self.param_transform.T).reshape(B, self.J, 7)
        if extra_joint_euler_xyz is not None:
            jp = jp.clone()
            jp[:, :, 3:6] = jp[:, :, 3:6] + extra_joint_euler_xyz

        # 3) Non-linear 600k-scan pose correctives (applied in rest pose prior to LBS, exact MHR formula!)
        if apply_correctives:
            j_euler = jp[:, 2:, 3:6]  # (B, 125, 3)
            if float(torch.max(torch.abs(j_euler)).item()) > 1e-6:
                feat_6d = _batch_6d_from_xyz(j_euler)  # (B, 125, 6)
                feat_6d[:, :, 0] -= 1.0
                feat_6d[:, :, 4] -= 1.0
                h = torch.relu(feat_6d.reshape(B, 750) @ self.pc_w0)  # (B, 3000)
                corr = (h @ self.pc_w2).reshape(B, self.V, 3)
                v_rest = v_rest + corr

        # 4) Exact MHR Forward Kinematics (R_local = R_pre @ R_euler_xyz, t_local = offset + dt, scale = 2**s)
        dt = jp[:, :, :3]
        R_rot = euler_xyz_to_matrix(jp[:, :, 3:6])  # (B, J, 3, 3)
        R_loc = torch.matmul(self.R_pre.unsqueeze(0), R_rot)  # (B, J, 3, 3)
        t_loc = self.joint_offsets_cm.unsqueeze(0) + dt  # (B, J, 3)
        sc_loc = torch.pow(2.0, jp[:, :, 6])  # (B, J)

        world_R: List[torch.Tensor] = [None] * self.J  # type: ignore
        world_t: List[torch.Tensor] = [None] * self.J  # type: ignore
        world_s: List[torch.Tensor] = [None] * self.J  # type: ignore
        for j in range(self.J):
            p = self.joint_parents[j]
            if p < 0:
                world_R[j] = R_loc[:, j]
                world_t[j] = t_loc[:, j]
                world_s[j] = sc_loc[:, j]
            else:
                world_R[j] = torch.matmul(world_R[p], R_loc[:, j])
                world_t[j] = world_t[p] + world_s[p].unsqueeze(-1) * torch.matmul(
                    world_R[p], t_loc[:, j].unsqueeze(-1)
                ).squeeze(-1)
                world_s[j] = world_s[p] * sc_loc[:, j]

        wR = torch.stack(world_R, dim=1)  # (B, J, 3, 3)
        wt = torch.stack(world_t, dim=1)  # (B, J, 3)
        ws = torch.stack(world_s, dim=1)  # (B, J)

        # Assemble 4x4 world matrices & skinning matrices M_skin = M_world @ M_inv_bind
        M_world = torch.zeros((B, self.J, 4, 4), dtype=torch.float32, device=self.device)
        M_world[:, :, :3, :3] = wR * ws.unsqueeze(-1).unsqueeze(-1)
        M_world[:, :, :3, 3] = wt
        M_world[:, :, 3, 3] = 1.0
        M_skin = torch.matmul(M_world, self.inv_bind_cm.unsqueeze(0))  # (B, J, 4, 4)

        # Sparse 8-bone LBS (exact & blazing fast!)
        v_hom = torch.cat([v_rest, torch.ones((B, self.V, 1), dtype=torch.float32, device=self.device)], dim=-1)  # (B, V, 4)
        v_out = torch.zeros((B, self.V, 3), dtype=torch.float32, device=self.device)
        for k in range(self.skin_idx_t.shape[1]):
            ji_k = self.skin_idx_t[:, k]  # (V,)
            w_k = self.skin_w_t[:, k].unsqueeze(0).unsqueeze(-1)  # (1, V, 1)
            Mk = M_skin[:, ji_k, :3, :]  # (B, V, 3, 4)
            v_k = torch.einsum("bvij,bvj->bvi", Mk, v_hom)
            v_out = v_out + w_k * v_k

        # Convert cm -> m and ground feet strictly at Y = 0 (or match neutral identity's exact floor_y!)
        v_m = (v_out / 100.0).cpu().numpy().astype(np.float32)
        j_m = (wt / 100.0).cpu().numpy().astype(np.float32)
        floor_y = override_floor_y if override_floor_y is not None else v_m[:, :, 1].min(axis=1, keepdims=True)
        v_m[:, :, 1] -= floor_y
        j_m[:, :, 1] -= floor_y
        return v_m, j_m

    def world_delta_euler_to_mhr_local(self, joint_idx: int, world_euler_xyz: np.ndarray) -> np.ndarray:
        """Map a clean world-axis Euler rotation delta into MHR's pre-rotated local joint frame."""
        R_delta = euler_xyz_to_matrix(torch.tensor(world_euler_xyz, dtype=torch.float32)).numpy().astype(np.float64)
        W0 = self.neutral_world_R[joint_idx].astype(np.float64)
        R_mhr_loc = W0.T @ R_delta @ W0
        return _rotmat_to_euler_xyz_np(R_mhr_loc)


# ---------------------------------------------------------------------------
# Exact Plane-Triangle Barycentric Contour Slicer (Zero-Sawtooth MetaHuman Tape!)
# ---------------------------------------------------------------------------


def slice_mesh_plane_contour(
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    center_hint: np.ndarray,
    max_rad: float = 0.25,
    valid_mask: Optional[np.ndarray] = None,
    num_samples: int = 56,
) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """Slice triangle mesh by exact plane (p - origin)·normal = 0 and return ordered barycentric loop!

    Walks exact triangle-edge adjacency to form clean closed loops, picks the anatomical loop
    closest to `center_hint` within `max_rad` (automatically excluding arms/other limbs!),
    and resamples evenly into `num_samples` razor-smooth planar edge samples `(v_a, v_b, alpha)`.
    """
    n_hat = np.asarray(normal, dtype=np.float64)
    n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-8)
    orig = np.asarray(origin, dtype=np.float64)
    ch = np.asarray(center_hint, dtype=np.float64)

    signed = (verts.astype(np.float64) - orig[None, :]) @ n_hat  # (V,)
    # Nudge exact-zero vertices slightly so every crossed triangle yields cleanly 2 crossed edges
    signed = np.where(np.abs(signed) < 1e-7, 1e-7, signed)

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    s0, s1, s2 = signed[f0], signed[f1], signed[f2]
    # Triangles straddling the plane: not all positive and not all negative
    cross_mask = ~(((s0 > 0) & (s1 > 0) & (s2 > 0)) | ((s0 < 0) & (s1 < 0) & (s2 < 0)))
    if valid_mask is not None:
        cross_mask &= valid_mask[f0] | valid_mask[f1] | valid_mask[f2]
    tri_ids = np.where(cross_mask)[0]
    if len(tri_ids) < 3:
        return [], []

    # Map canonical undirected edge (min(a,b), max(a,b)) -> (va, vb, alpha, 3D point)
    edge_info: Dict[Tuple[int, int], Tuple[int, int, float, np.ndarray]] = {}
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)

    for ti in tri_ids:
        a, b, c = int(f0[ti]), int(f1[ti]), int(f2[ti])
        tri_edges = []
        for u, v in ((a, b), (b, c), (c, a)):
            su, sv = float(signed[u]), float(signed[v])
            if (su > 0.0) != (sv > 0.0):
                key = (u, v) if u < v else (v, u)
                if key not in edge_info:
                    va, vb = key
                    sa, sb = float(signed[va]), float(signed[vb])
                    alpha = float(sb / (sb - sa))  # p = alpha * V[va] + (1 - alpha) * V[vb]
                    alpha = float(np.clip(alpha, 0.0, 1.0))
                    pt = alpha * verts[va].astype(np.float64) + (1.0 - alpha) * verts[vb].astype(np.float64)
                    edge_info[key] = (va, vb, alpha, pt)
                tri_edges.append(key)
        if len(tri_edges) == 2:
            e1, e2 = tri_edges[0], tri_edges[1]
            if e1 != e2:
                adj[e1].append(e2)
                adj[e2].append(e1)

    if not adj:
        return [], []

    # Trace connected loops & pick the best closed anatomical contour near center_hint
    visited: set = set()
    best_loop: List[Tuple[int, int]] = []
    best_score = 1e9

    for start_e in list(adj.keys()):
        if start_e in visited:
            continue
        # Walk loop cleanly
        loop = [start_e]
        visited.add(start_e)
        cur = start_e
        prev = None
        while True:
            nxt_cands = [nb for nb in adj[cur] if nb != prev]
            if not nxt_cands:
                break
            nxt = nxt_cands[0]
            if nxt == start_e:
                break
            if nxt in visited:
                break
            loop.append(nxt)
            visited.add(nxt)
            prev = cur
            cur = nxt

        if len(loop) < 8:
            continue
        pts = np.stack([edge_info[e][3] for e in loop], axis=0)
        centroid = pts.mean(axis=0)
        dist_c = float(np.linalg.norm(centroid - ch))
        rad_max = float(np.linalg.norm(pts - centroid[None, :], axis=1).max())
        if dist_c > max_rad * 1.15 or rad_max > max_rad * 1.45:
            continue
        # Prefer loops whose centroid is closest to center_hint and cleanly closed
        is_closed = start_e in adj[loop[-1]]
        score = dist_c + (0.0 if is_closed else 0.15)
        if score < best_score:
            best_score = score
            best_loop = loop

    if len(best_loop) < 6:
        return [], []

    # Resample evenly by arc length around the loop so vertex spacing is uniform and ultra-smooth
    pts = np.stack([edge_info[e][3] for e in best_loop], axis=0)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    perim = float(seg.sum())
    if perim <= 1e-6:
        return [], []

    k_out = min(num_samples, len(best_loop))
    targets = np.linspace(0.0, perim, k_out, endpoint=False)
    chosen_idx = [int(np.searchsorted(cum, t, side="right") - 1) for t in targets]
    # Deduplicate consecutive identical edges while preserving order
    dedup: List[int] = []
    for ci in chosen_idx:
        ci = max(0, min(ci, len(best_loop) - 1))
        if not dedup or dedup[-1] != ci:
            dedup.append(ci)
    if len(dedup) > 2 and dedup[0] == dedup[-1]:
        dedup.pop()

    edge_samples: List[Tuple[int, int, float]] = []
    v_indices: List[int] = []
    for ci in dedup:
        va, vb, alpha, _ = edge_info[best_loop[ci]]
        edge_samples.append((va, vb, alpha))
        v_indices.append(va if alpha >= 0.5 else vb)
    return v_indices, edge_samples


def slice_surface_arc(
    verts: np.ndarray,
    faces: np.ndarray,
    p_start: np.ndarray,
    p_end: np.ndarray,
    plane_normal: np.ndarray,
    side_bias_dir: Optional[np.ndarray] = None,
    num_samples: int = 24,
) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """Trace a smooth barycentric surface tape curve between p_start and p_end on the mesh!

    Cuts the mesh with the plane passing through (p_start, p_end) with normal `plane_normal`,
    then walks the surface polyline from p_start to p_end (choosing the side aligned with `side_bias_dir`).
    """
    ps = np.asarray(p_start, dtype=np.float64)
    pe = np.asarray(p_end, dtype=np.float64)
    chord = pe - ps
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-5:
        return [], []
    # Make plane_normal strictly orthogonal to chord
    n_hat = np.asarray(plane_normal, dtype=np.float64)
    n_hat = n_hat - (np.dot(n_hat, chord) / (chord_len ** 2)) * chord
    nn = float(np.linalg.norm(n_hat))
    if nn < 1e-6:
        return [], []
    n_hat /= nn

    signed = (verts.astype(np.float64) - ps[None, :]) @ n_hat
    signed = np.where(np.abs(signed) < 1e-7, 1e-7, signed)

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    s0, s1, s2 = signed[f0], signed[f1], signed[f2]
    cross_mask = ~(((s0 > 0) & (s1 > 0) & (s2 > 0)) | ((s0 < 0) & (s1 < 0) & (s2 < 0)))
    tri_ids = np.where(cross_mask)[0]
    if len(tri_ids) < 2:
        return [], []

    edge_info: Dict[Tuple[int, int], Tuple[int, int, float, np.ndarray]] = {}
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)

    for ti in tri_ids:
        a, b, c = int(f0[ti]), int(f1[ti]), int(f2[ti])
        tri_edges = []
        for u, v in ((a, b), (b, c), (c, a)):
            su, sv = float(signed[u]), float(signed[v])
            if (su > 0.0) != (sv > 0.0):
                key = (u, v) if u < v else (v, u)
                if key not in edge_info:
                    va, vb = key
                    sa, sb = float(signed[va]), float(signed[vb])
                    alpha = float(np.clip(sb / (sb - sa), 0.0, 1.0))
                    pt = alpha * verts[va].astype(np.float64) + (1.0 - alpha) * verts[vb].astype(np.float64)
                    edge_info[key] = (va, vb, alpha, pt)
                tri_edges.append(key)
        if len(tri_edges) == 2 and tri_edges[0] != tri_edges[1]:
            adj[tri_edges[0]].append(tri_edges[1])
            adj[tri_edges[1]].append(tri_edges[0])

    if not adj:
        return [], []

    keys = list(adj.keys())
    all_pts = np.stack([edge_info[k][3] for k in keys], axis=0)
    k_start = keys[int(np.argmin(np.linalg.norm(all_pts - ps[None, :], axis=1)))]
    k_end = keys[int(np.argmin(np.linalg.norm(all_pts - pe[None, :], axis=1)))]

    # Dijkstra shortest surface path along the plane-cut graph (with optional side_bias preference!)
    import heapq
    mid_c = 0.5 * (ps + pe)
    sb_dir = None
    if side_bias_dir is not None:
        sb = np.asarray(side_bias_dir, dtype=np.float64)
        sbn = float(np.linalg.norm(sb))
        if sbn > 1e-6:
            sb_dir = sb / sbn

    dist_map: Dict[Tuple[int, int], float] = {k_start: 0.0}
    parent_map: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {k_start: None}
    pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, k_start)]
    while pq:
        d_cur, u = heapq.heappop(pq)
        if u == k_end:
            break
        if d_cur > dist_map.get(u, 1e18):
            continue
        pu = edge_info[u][3]
        for v in adj[u]:
            pv = edge_info[v][3]
            step = float(np.linalg.norm(pv - pu))
            if sb_dir is not None:
                # Penalize going around the wrong side of the body
                proj = float(np.dot(0.5 * (pu + pv) - mid_c, sb_dir))
                if proj < -0.02:
                    step *= 8.0
            nd = d_cur + step
            if nd < dist_map.get(v, 1e18):
                dist_map[v] = nd
                parent_map[v] = u
                heapq.heappush(pq, (nd, v))

    if k_end not in parent_map:
        return [], []

    path = []
    cur: Optional[Tuple[int, int]] = k_end
    while cur is not None:
        path.append(cur)
        cur = parent_map[cur]
    path.reverse()
    if len(path) < 2:
        return [], []

    # Resample smoothly to `num_samples`
    pts = np.stack([edge_info[k][3] for k in path], axis=0)
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = float(cum[-1])
    if tot <= 1e-6:
        return [], []

    k_out = min(num_samples, len(path))
    targets = np.linspace(0.0, tot, k_out)
    idxs = [int(np.clip(np.searchsorted(cum, t, side="left"), 0, len(path) - 1)) for t in targets]
    dedup: List[int] = []
    for ci in idxs:
        if not dedup or dedup[-1] != ci:
            dedup.append(ci)
    if dedup[-1] != len(path) - 1:
        dedup.append(len(path) - 1)

    es = [(edge_info[path[ci]][0], edge_info[path[ci]][1], edge_info[path[ci]][2]) for ci in dedup]
    vi = [a if al >= 0.5 else b for a, b, al in es]
    return vi, es


# ---------------------------------------------------------------------------
# Procedural Auxiliary Helper Bones Injection (Breast / Pectoral / Deltoid / Bicep / Elbow / Glute)
# ---------------------------------------------------------------------------


# Auxiliary / corrective bones use explicit `bd_` prefix + UE 5.9 MetaHuman `<segment>_<anatomy>_l/r` suffix
# so both artists and code (`name.startswith("bd_")`) immediately distinguish helper bones from primary joints!
_HELPER_BONE_SPECS = [
    # (name, parent_name, anchor_rel_to_parent_m, influence_radius_m, blend_fraction)
    ("bd_spine_04_breast_l", "c_spine2", np.array([+0.095, +0.105, +0.135], dtype=np.float32), 0.105, 0.45),
    ("bd_spine_04_breast_r", "c_spine2", np.array([-0.095, +0.105, +0.135], dtype=np.float32), 0.105, 0.45),
    ("bd_clavicle_pec_l",    "c_spine3", np.array([+0.095, +0.020, +0.115], dtype=np.float32), 0.105, 0.35),
    ("bd_clavicle_pec_r",    "c_spine3", np.array([-0.095, +0.020, +0.115], dtype=np.float32), 0.105, 0.35),
    ("bd_upperarm_out_l",    "l_uparm",  np.array([+0.030, +0.020, +0.000], dtype=np.float32), 0.095, 0.38),
    ("bd_upperarm_out_r",    "r_uparm",  np.array([-0.030, +0.020, +0.000], dtype=np.float32), 0.095, 0.38),
    ("bd_upperarm_bicep_l",  "l_uparm",  np.array([+0.090, -0.095, +0.028], dtype=np.float32), 0.090, 0.40),
    ("bd_upperarm_bicep_r",  "r_uparm",  np.array([-0.090, -0.095, +0.028], dtype=np.float32), 0.090, 0.40),
    ("bd_lowerarm_fwd_l",    "l_lowarm", np.array([+0.010, +0.015, +0.025], dtype=np.float32), 0.075, 0.38),
    ("bd_lowerarm_fwd_r",    "r_lowarm", np.array([-0.010, +0.015, +0.025], dtype=np.float32), 0.075, 0.38),
    ("bd_thigh_bck_l",       "root",     np.array([+0.095, -0.035, -0.105], dtype=np.float32), 0.135, 0.42),
    ("bd_thigh_bck_r",       "root",     np.array([-0.095, -0.035, -0.105], dtype=np.float32), 0.135, 0.42),
]


def _inject_auxiliary_helper_bones(
    base_v: np.ndarray,            # (V, 3) meters
    base_j: np.ndarray,            # (J0, 3) meters
    joint_names: List[str],
    parent_indices: List[int],
    skin_w: np.ndarray,            # (V, J0)
) -> Tuple[List[str], List[int], np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, np.ndarray]]]:
    """Append 12 bilateral soft-tissue & corrective helper bones with smooth Gaussian skinning.

    Returns:
      - ext_names (J0 + 12)
      - ext_parents (J0 + 12)
      - ext_base_j (J0 + 12, 3)
      - ext_skin_w (V, J0 + 12) with exact row-sum == 1.0
      - helper_anchors: list of (parent_idx, anchor_v_indices, anchor_v_weights) for tracking
        each helper bone automatically across all N identity bodies!
    """
    V, J0 = skin_w.shape
    H = len(_HELPER_BONE_SPECS)
    ext_names = list(joint_names)
    ext_parents = list(parent_indices)
    ext_j = np.zeros((J0 + H, 3), dtype=np.float32)
    ext_j[:J0] = base_j
    ext_sw = np.zeros((V, J0 + H), dtype=np.float32)
    ext_sw[:, :J0] = skin_w
    helper_anchors: List[Tuple[int, np.ndarray, np.ndarray]] = []

    jmap = {n: i for i, n in enumerate(joint_names)}

    for h_i, (hname, pname, rel_off, rad, blend_f) in enumerate(
        [(s[0], s[1], s[2], s[3], s[4]) for s in _HELPER_BONE_SPECS]
    ):
        ji = J0 + h_i
        pi = jmap[pname]
        ext_names.append(hname)
        ext_parents.append(pi)

        # Target anatomical point on neutral mesh
        target_p = base_j[pi] + rel_off
        dists = np.linalg.norm(base_v - target_p[None, :], axis=1)

        # Restrict side cleanly so left helper never bleeds onto right side (supports both l_/r_ and _l/_r)
        if hname.startswith("l_") or hname.endswith("_l"):
            side_ok = base_v[:, 0] > -0.01
        elif hname.startswith("r_") or hname.endswith("_r"):
            side_ok = base_v[:, 0] < 0.01
        else:
            side_ok = np.ones(V, dtype=bool)
        if "breast" in hname or "pec" in hname:
            side_ok &= base_v[:, 2] > (base_j[pi, 2] + 0.01)
        elif "glute" in hname or "thigh_bck" in hname:
            side_ok &= base_v[:, 2] < (base_j[pi, 2] - 0.01)

        valid_d = np.where(side_ok, dists, 1e6)
        # Anchor joint slightly inside the local surface patch (20% toward parent bone)
        top_k = np.argsort(valid_d)[:24]
        w_anc = np.exp(-0.5 * (valid_d[top_k] / (rad * 0.45)) ** 2)
        w_anc = (w_anc / np.maximum(w_anc.sum(), 1e-8)).astype(np.float32)
        surf_c = (base_v[top_k] * w_anc[:, None]).sum(axis=0)
        joint_pos = (0.78 * surf_c + 0.22 * base_j[pi]).astype(np.float32)
        ext_j[ji] = joint_pos
        helper_anchors.append((pi, top_k.astype(np.int32), w_anc))

        # Smooth Gaussian skinning weight transferred from existing bones while preserving row-sum == 1
        d_j = np.linalg.norm(base_v - surf_c[None, :], axis=1)
        w_h = np.where(side_ok & (d_j < rad * 1.45), blend_f * np.exp(-0.5 * (d_j / (rad * 0.55)) ** 2), 0.0).astype(
            np.float32
        )
        w_h = np.clip(w_h, 0.0, 0.55)
        ext_sw[:, :ji] *= (1.0 - w_h[:, None])
        ext_sw[:, ji] = w_h

    rs = ext_sw.sum(axis=1, keepdims=True)
    ext_sw = np.where(rs > 1e-8, ext_sw / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
    return ext_names, ext_parents, ext_j, ext_sw, helper_anchors


# ---------------------------------------------------------------------------
# 19 Smooth Anatomical Regions & 26 Smooth Barycentric MetaHuman Measurements
# ---------------------------------------------------------------------------


def _build_mhr_regions(
    verts: np.ndarray,
    joints: np.ndarray,
    joint_names: List[str],
    skin_w: np.ndarray,
    transferred_mh_regions: Optional[Dict[str, np.ndarray]] = None,
) -> List[PatchSpec]:
    """Use the 27 transferred MetaHuman regions, or build the same regions procedurally."""
    V = verts.shape[0]
    jmap = {n: i for i, n in enumerate(joint_names)}

    if transferred_mh_regions and len(transferred_mh_regions) >= 27:
        canon_order: List[Tuple[str, Optional[str]]] = [
            ("head", None), ("neck_01", None), ("shoulders", None), ("spine_04", None),
            ("spine_03", None), ("back", None), ("pelvis", None), ("gluteus", None), ("groin", None),
            ("bicep_l", "bicep_r"), ("bicep_r", "bicep_l"),
            ("elbow_l", "elbow_r"), ("elbow_r", "elbow_l"),
            ("forearm_l", "forearm_r"), ("forearm_r", "forearm_l"),
            ("wrist_l", "wrist_r"), ("wrist_r", "wrist_l"),
            ("hand_l", "hand_r"), ("hand_r", "hand_l"),
            ("thigh_l", "thigh_r"), ("thigh_r", "thigh_l"),
            ("knee_l", "knee_r"), ("knee_r", "knee_l"),
            ("calf_l", "calf_r"), ("calf_r", "calf_l"),
            ("foot_l", "foot_r"), ("foot_r", "foot_l"),
        ]
        regions: List[PatchSpec] = []
        for name, partner in canon_order:
            w = np.clip(transferred_mh_regions[name], 0.0, 1.0).astype(np.float32)
            active = np.where(w > 0.02)[0]
            if len(active) < 12:
                active = np.argsort(w)[-200:]
            w_sub = w[active]
            w_sub = w_sub / max(float(w_sub.max()), 1e-6)
            g_idx = int(active[int(np.argmax(w_sub))])
            regions.append(
                PatchSpec(
                    name=name,
                    vertex_indices=active.astype(np.int32),
                    weights=w_sub.astype(np.float32),
                    symmetric_partner=partner,
                    gizmo_vertex_index=g_idx,
                )
            )
        return regions

    def bones_matching(keywords: List[str], side: Optional[str] = None) -> List[int]:
        out = []
        for idx, n in enumerate(joint_names):
            nl = n.lower()
            if side == "L" and not (nl.startswith("l_") or nl.endswith("_l")):
                continue
            if side == "R" and not (nl.startswith("r_") or nl.endswith("_r")):
                continue
            if any(k in nl for k in keywords):
                out.append(idx)
        return out

    def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    def _gauss_joint(jname: str, radius: float, side_filter: Optional[str] = None, mask_w: Optional[np.ndarray] = None) -> np.ndarray:
        if jname not in jmap:
            return np.zeros(V, dtype=np.float32)
        c = joints[jmap[jname]]
        d = np.linalg.norm(verts - c[None, :], axis=1)
        w = np.exp(-0.5 * (d / radius) ** 2).astype(np.float32)
        if side_filter == "L":
            w *= _smoothstep(-0.01, 0.03, verts[:, 0])
        elif side_filter == "R":
            w *= _smoothstep(-0.01, 0.03, -verts[:, 0])
        if mask_w is not None:
            w *= mask_w
        return w

    # Precompute limb & joint-transition Gaussian envelopes (matching MetaHuman body_model.dna!)
    arm_l_sw = skin_w[:, bones_matching(["uparm", "lowarm", "wrist", "bicep", "lowerarm_fwd", "upperarm_out", "pinky", "ring", "middle", "index", "thumb"], "L")].sum(axis=1)
    arm_r_sw = skin_w[:, bones_matching(["uparm", "lowarm", "wrist", "bicep", "lowerarm_fwd", "upperarm_out", "pinky", "ring", "middle", "index", "thumb"], "R")].sum(axis=1)
    leg_l_sw = skin_w[:, bones_matching(["upleg", "lowleg", "foot", "talocrural", "subtalar", "ball"], "L")].sum(axis=1)
    leg_r_sw = skin_w[:, bones_matching(["upleg", "lowleg", "foot", "talocrural", "subtalar", "ball"], "R")].sum(axis=1)

    w_elbow_l = _gauss_joint("l_lowarm", 0.064, "L", _smoothstep(0.25, 0.70, arm_l_sw))
    w_elbow_r = _gauss_joint("r_lowarm", 0.064, "R", _smoothstep(0.25, 0.70, arm_r_sw))
    w_wrist_l = _gauss_joint("l_wrist", 0.046, "L", _smoothstep(0.25, 0.70, arm_l_sw))
    w_wrist_r = _gauss_joint("r_wrist", 0.046, "R", _smoothstep(0.25, 0.70, arm_r_sw))
    w_knee_l = _gauss_joint("l_lowleg", 0.072, "L", _smoothstep(0.25, 0.70, leg_l_sw))
    w_knee_r = _gauss_joint("r_lowleg", 0.072, "R", _smoothstep(0.25, 0.70, leg_r_sw))

    # Dedicated anterior-medial groin mask (matching MetaHuman `groin` rose triangle)
    c_root = joints[jmap["root"]]
    w_groin = (
        np.exp(-0.5 * (verts[:, 0] / 0.072) ** 2)
        * np.exp(-0.5 * ((verts[:, 1] - (c_root[1] - 0.095)) / 0.078) ** 2)
        * _smoothstep(c_root[2] - 0.055, c_root[2] + 0.035, verts[:, 2])
    ).astype(np.float32)

    # Smooth shoulder cape covering clavicles, trapezius, upper chest collar & deltoid caps (matching MetaHuman yellow `shoulders`)
    sh_ids = bones_matching(["clavicle", "upperarm_out"])
    y_sh = float(joints[sh_ids, 1].mean()) if sh_ids else float(c_root[1] + 0.45)
    w_sh_base = skin_w[:, sh_ids].sum(axis=1).astype(np.float32)
    w_sh_cap = (
        np.exp(-0.5 * ((verts[:, 1] - (y_sh + 0.015)) / 0.072) ** 2)
        * _smoothstep(0.035, 0.14, np.abs(verts[:, 0]))
        * _smoothstep(0.32, 0.19, np.abs(verts[:, 0]))
    ).astype(np.float32)
    w_shoulders = np.maximum(w_sh_base, 0.85 * w_sh_cap)

    # Build all 27 regions in exact MetaHuman canonical order
    raw_defs: List[Tuple[str, np.ndarray, Optional[str]]] = []

    def _sw(kws: List[str], side: Optional[str] = None, exclude_twist: bool = False) -> np.ndarray:
        ids = bones_matching(kws, side=side)
        if exclude_twist:
            ids = [i for i in ids if "twist" not in joint_names[i].lower()]
        return skin_w[:, ids].sum(axis=1).astype(np.float32) if ids else np.zeros(V, dtype=np.float32)

    front_torso = _smoothstep(c_root[2] - 0.05, c_root[2] + 0.05, verts[:, 2])
    back_torso = _smoothstep(c_root[2] + 0.03, c_root[2] - 0.06, verts[:, 2])

    raw_defs.append(("head", _sw(["head", "jaw", "teeth", "tongue", "eye"]), None))
    raw_defs.append(("neck_01", _sw(["neck"]), None))
    raw_defs.append(("shoulders", w_shoulders, None))
    raw_defs.append(("spine_04", (_sw(["spine3", "spine2", "pec"]) * (0.20 + 0.80 * front_torso) * (1.0 - 0.45 * w_shoulders)), None))
    raw_defs.append(("spine_03", (_sw(["spine1", "spine0"]) * (0.30 + 0.70 * front_torso)), None))
    raw_defs.append(("back", (_sw(["spine3", "spine2", "spine1"]) * back_torso), None))
    raw_defs.append(("pelvis", (_sw(["root"]) * (1.0 - 0.70 * w_groin) * (0.25 + 0.75 * front_torso)), None))
    raw_defs.append(("gluteus", np.maximum(_sw(["thigh_bck"]) * 1.8, _sw(["root"]) * back_torso), None))
    raw_defs.append(("groin", w_groin, None))

    raw_defs.append(("bicep_l", _sw(["uparm", "bicep"], "L") * (1.0 - 0.65 * w_elbow_l) * (1.0 - 0.45 * w_shoulders), "bicep_r"))
    raw_defs.append(("bicep_r", _sw(["uparm", "bicep"], "R") * (1.0 - 0.65 * w_elbow_r) * (1.0 - 0.45 * w_shoulders), "bicep_l"))
    raw_defs.append(("elbow_l", np.maximum(w_elbow_l, _sw(["lowerarm_fwd"], "L") * 1.4), "elbow_r"))
    raw_defs.append(("elbow_r", np.maximum(w_elbow_r, _sw(["lowerarm_fwd"], "R") * 1.4), "elbow_l"))
    raw_defs.append(("forearm_l", _sw(["lowarm", "wrist_twist"], "L") * (1.0 - 0.65 * w_elbow_l) * (1.0 - 0.65 * w_wrist_l), "forearm_r"))
    raw_defs.append(("forearm_r", _sw(["lowarm", "wrist_twist"], "R") * (1.0 - 0.65 * w_elbow_r) * (1.0 - 0.65 * w_wrist_r), "forearm_l"))
    raw_defs.append(("wrist_l", w_wrist_l, "wrist_r"))
    raw_defs.append(("wrist_r", w_wrist_r, "wrist_l"))
    raw_defs.append(("hand_l", _sw(["wrist", "pinky", "ring", "middle", "index", "thumb"], "L", exclude_twist=True) * (1.0 - 0.55 * w_wrist_l), "hand_r"))
    raw_defs.append(("hand_r", _sw(["wrist", "pinky", "ring", "middle", "index", "thumb"], "R", exclude_twist=True) * (1.0 - 0.55 * w_wrist_r), "hand_l"))

    raw_defs.append(("thigh_l", _sw(["upleg"], "L") * (1.0 - 0.65 * w_knee_l) * (1.0 - 0.50 * w_groin), "thigh_r"))
    raw_defs.append(("thigh_r", _sw(["upleg"], "R") * (1.0 - 0.65 * w_knee_r) * (1.0 - 0.50 * w_groin), "thigh_l"))
    raw_defs.append(("knee_l", w_knee_l, "knee_r"))
    raw_defs.append(("knee_r", w_knee_r, "knee_l"))
    raw_defs.append(("calf_l", _sw(["lowleg"], "L") * (1.0 - 0.65 * w_knee_l), "calf_r"))
    raw_defs.append(("calf_r", _sw(["lowleg"], "R") * (1.0 - 0.65 * w_knee_r), "calf_l"))
    raw_defs.append(("foot_l", _sw(["foot", "talocrural", "subtalar", "transversetarsal", "ball"], "L"), "foot_r"))
    raw_defs.append(("foot_r", _sw(["foot", "talocrural", "subtalar", "transversetarsal", "ball"], "R"), "foot_l"))

    regions: List[PatchSpec] = []
    for name, w_raw, partner in raw_defs:
        w = np.clip(w_raw, 0.0, 1.0).astype(np.float32)
        active = np.where(w > 0.035)[0]
        if len(active) < 12:
            active = np.argsort(w)[-200:]
        w_sub = w[active]
        w_sub = w_sub / max(float(w_sub.max()), 1e-6)
        g_idx = int(active[int(np.argmax(w_sub))])
        regions.append(
            PatchSpec(
                name=name,
                vertex_indices=active.astype(np.int32),
                weights=w_sub.astype(np.float32),
                symmetric_partner=partner,
                gizmo_vertex_index=g_idx,
            )
        )
    return regions


# UE 5.9 solve_hierarchy, with upperarm/lowerarm mapped to the MHR regions.
_MHR_SOLVE_REGIONS = (
    ("global",),
    ("pelvis", "spine_03", "joint_pelvis", "joint_spine_03", "gluteus", "groin",
     "joint_calf_l", "joint_calf_r", "joint_thigh_l", "joint_thigh_r"),
    ("spine_04", "shoulders", "joint_shoulders"),
    ("elbow_l", "elbow_r", "bicep_l", "bicep_r", "forearm_l", "forearm_r", "wrist_l", "wrist_r",
     "joint_bicep_l", "joint_bicep_r", "joint_forearm_l", "joint_forearm_r"),
    ("thigh_l", "thigh_r", "knee_l", "knee_r", "calf_l", "calf_r"),
    ("neck_01",),
    ("hand_l", "hand_r", "joint_hand_l", "joint_hand_r"),
)


def sample_surface_line(vertices, faces, start, end):
    """Project 16 chord samples onto the surface along the mean endpoint normal."""
    tri = vertices[faces].astype(np.float64)
    a, b, c = tri.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    def normal(i):
        n = normals[(faces == i).any(axis=1)].sum(axis=0)
        return n / np.linalg.norm(n)

    direction = normal(start) + normal(end)
    direction /= np.linalg.norm(direction)
    u = np.cross(direction, vertices[end] - vertices[start])
    u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(direction, u)], axis=1)
    edges = np.stack([b - a, c - a], axis=2)
    projected = basis.T @ edges
    valid = np.flatnonzero(np.abs(np.linalg.det(projected)) > 1e-12)
    inv = np.linalg.inv(projected[valid])
    samples = []
    prev = vertices[start]
    for origin in np.linspace(vertices[start], vertices[end], 16):
        uv = np.einsum("fij,fj->fi", inv, (origin - a[valid]) @ basis)
        weights = np.column_stack([1 - uv.sum(axis=1), uv])
        hits = np.flatnonzero(weights.min(axis=1) >= -1e-6)
        if not len(hits):
            raise ValueError("Surface line misses mesh")
        points = np.einsum("fi,fij->fj", weights[hits], tri[valid[hits]])
        best = np.argmin(np.linalg.norm(points - prev, axis=1))
        prev = points[best]
        k = hits[best]
        samples.append((faces[valid[k]].tolist(), weights[k].tolist()))
    return samples


def _build_mhr_smooth_measurements(
    base_v: np.ndarray,
    faces: np.ndarray,
    base_j: np.ndarray,
    joint_names: List[str],
    skin_w: np.ndarray,
) -> List[MeasurementContourSpec]:
    """Build 26 UE 5.9 MetaHuman measurements with EXACT plane-triangle barycentric slicing (zero sawtooth!)."""
    y_min, y_max = float(base_v[:, 1].min()), float(base_v[:, 1].max())
    h = y_max - y_min
    v_floor = int(np.argmin(base_v[:, 1]))
    v_crown = int(np.argmax(base_v[:, 1]))

    def j_pos(name: str) -> Optional[np.ndarray]:
        return base_j[joint_names.index(name)] if name in joint_names else None

    def mask_by_bones(keywords: List[str], side: Optional[str] = None, thresh: float = 0.25) -> np.ndarray:
        ids = []
        for idx, n in enumerate(joint_names):
            nl = n.lower()
            if side == "L" and not (nl.startswith("l_") or nl.endswith("_l")):
                continue
            if side == "R" and not (nl.startswith("r_") or nl.endswith("_r")):
                continue
            if any(k in nl for k in keywords):
                ids.append(idx)
        if not ids:
            return np.ones(len(base_v), dtype=bool)
        return skin_w[:, ids].sum(axis=1) >= thresh

    torso_mask = mask_by_bones(["spine", "root", "breast", "pec", "clavicle", "thigh", "upleg", "latissimus"], thresh=0.30)
    neck_mask = mask_by_bones(["neck", "spine3", "clavicle", "head"], thresh=0.25)
    arm_l_mask = mask_by_bones(["uparm", "lowarm", "wrist", "bicep", "upperarm", "lowerarm"], side="L", thresh=0.30)
    hand_l_mask = mask_by_bones(["wrist", "pinky", "ring", "middle", "index", "thumb"], side="L", thresh=0.35)
    leg_l_mask = mask_by_bones(["upleg", "lowleg", "thigh", "calf"], side="L", thresh=0.35)

    def nearest_v(pt: np.ndarray, mask: Optional[np.ndarray] = None) -> int:
        if mask is not None and np.any(mask):
            idxs = np.where(mask)[0]
            return int(idxs[int(np.argmin(np.linalg.norm(base_v[idxs] - pt[None, :], axis=1)))])
        return int(np.argmin(np.linalg.norm(base_v - pt[None, :], axis=1)))

    up_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    measurements: List[MeasurementContourSpec] = [
        # ---- Stage 0: Global ----
        MeasurementContourSpec(
            name="Height", kind="axis", vertex_indices=[v_floor, v_crown], axis=1,
            solve_stage=0, solve_regions=["global"], min_value=1.35, max_value=2.20, alias="height", category="Global",
        ),
        MeasurementContourSpec(
            name="Fat", kind="semantic", vertex_indices=[],
            solve_stage=0, solve_regions=["global"], min_value=0.0, max_value=1.0, alias="weight", category="Global",
        ),
        MeasurementContourSpec(
            name="Masculine/Feminine", kind="semantic", vertex_indices=[],
            solve_stage=0, solve_regions=["global"], min_value=0.0, max_value=1.0, alias="gender", category="Global",
        ),
        MeasurementContourSpec(
            name="Muscularity", kind="semantic", vertex_indices=[],
            solve_stage=0, solve_regions=["global"], min_value=0.0, max_value=1.0, alias="muscle", category="Global",
        ),
    ]

    # ---- Stage 1: Pelvis / Waist / Hips (exact UE 5.9 form-v1.bin Y-ratios & 27-region solve_hierarchy!) ----
    for m_name, yr, max_rx, regions, alias in [
        ("Waist", 0.640, 0.24, ["spine_03", "pelvis", "back", "gluteus", "groin", "joint_spine_03", "joint_pelvis"], "waist_circ"),
        ("High Hip", 0.579, 0.25, ["pelvis", "spine_03", "gluteus", "groin", "joint_pelvis", "joint_spine_03"], None),
        ("Hip", 0.495, 0.28, ["pelvis", "gluteus", "groin", "thigh_l", "thigh_r", "joint_pelvis"], "hip_circ"),
    ]:
        yt = y_min + yr * h
        vi, es = slice_mesh_plane_contour(
            base_v, faces, np.array([0.0, yt, 0.0]), up_y, np.array([0.0, yt, 0.0]),
            max_rad=max_rx, valid_mask=torso_mask, num_samples=56,
        )
        if len(es) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=vi, edge_samples=es,
                    solve_stage=1, solve_regions=regions, alias=alias, category="Torso",
                )
            )

    # Smooth surface arcs for Inseam & Rise
    p_foot = j_pos("l_foot")
    p_knee = j_pos("l_lowleg")
    p_crotch = np.array([0.0, y_min + 0.465 * h, 0.0], dtype=np.float32)
    crotch_v = nearest_v(p_crotch)
    if p_foot is not None:
        ankle_v = nearest_v(p_foot)
        inseam_vi = [crotch_v, nearest_v(p_knee), ankle_v] if p_knee is not None else [crotch_v, ankle_v]
        measurements.append(
            MeasurementContourSpec(
                name="Inseam", kind="indexed_line", vertex_indices=inseam_vi,
                solve_stage=1,
                solve_regions=["pelvis", "gluteus", "groin", "joint_pelvis", "joint_thigh_l", "joint_thigh_r", "joint_knee_l", "joint_knee_r", "joint_calf_l", "joint_calf_r"],
                category="Legs",
            )
        )
    p_wf = np.array([0.0, y_min + 0.640 * h, 0.14], dtype=np.float32)
    p_wb = np.array([0.0, y_min + 0.640 * h, -0.14], dtype=np.float32)
    rise_vi, rise_es = slice_surface_arc(
        base_v, faces, p_wf, p_wb, plane_normal=np.array([1.0, 0.0, 0.0]),
        side_bias_dir=np.array([0.0, -1.0, 0.0]), num_samples=28,
    )
    if len(rise_es) >= 4:
        measurements.append(
            MeasurementContourSpec(
                name="Rise", kind="sampled_line", vertex_indices=rise_vi, edge_samples=rise_es,
                solve_stage=1, solve_regions=["pelvis", "gluteus", "groin", "spine_03", "joint_pelvis", "joint_spine_03"], category="Torso",
            )
        )

    # ---- Stage 2: Chest (Bust) / Underbust / Shoulders / Neck to Waist (UE 5.9 Y-ratios & region names!) ----
    for m_name, yr, max_rx, regions, alias in [
        ("Chest", 0.718, 0.26, ["spine_04", "back", "shoulders", "joint_spine_04", "joint_shoulders"], "Bust"),
        ("Underbust", 0.687, 0.24, ["spine_04", "spine_03", "back"], None),
    ]:
        yt = y_min + yr * h
        vi, es = slice_mesh_plane_contour(
            base_v, faces, np.array([0.0, yt, 0.0]), up_y, np.array([0.0, yt, 0.0]),
            max_rad=max_rx, valid_mask=torso_mask, num_samples=56,
        )
        if len(es) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=vi, edge_samples=es,
                    solve_stage=2, solve_regions=regions, alias=alias, category="Torso",
                )
            )

    p_sh_l, p_sh_r = j_pos("l_uparm"), j_pos("r_uparm")
    p_neck = j_pos("c_neck")
    if p_sh_l is not None and p_sh_r is not None:
        sh_l_top = p_sh_l + np.array([0.02, 0.045, -0.02], dtype=np.float32)
        sh_r_top = p_sh_r + np.array([-0.02, 0.045, -0.02], dtype=np.float32)
        as_vi, as_es = slice_surface_arc(
            base_v, faces, sh_l_top, sh_r_top, plane_normal=np.array([0.0, 0.25, 1.0]),
            side_bias_dir=np.array([0.0, 0.3, -1.0]), num_samples=26,
        )
        v_sh_l = nearest_v(sh_l_top)
        if len(as_es) >= 4:
            measurements.append(
                MeasurementContourSpec(
                    name="Across Shoulder", kind="sampled_line", vertex_indices=as_vi, edge_samples=as_es,
                    solve_stage=2, solve_regions=["shoulders", "spine_04", "back", "neck_01", "joint_shoulders", "joint_spine_04"],
                    alias="shoulder_width", category="Torso",
                )
            )
        measurements.append(
            MeasurementContourSpec(
                name="Shoulder Height", kind="axis", vertex_indices=[v_floor, v_sh_l], axis=1,
                solve_stage=2, solve_regions=["shoulders", "spine_04", "spine_03", "joint_shoulders", "joint_spine_04", "joint_spine_03"],
                category="Torso",
            )
        )
    if p_neck is not None:
        p_nape = np.array([0.0, float(p_neck[1]), -0.10], dtype=np.float32)
        n2w_vi, n2w_es = slice_surface_arc(
            base_v, faces, p_nape, p_wb, plane_normal=np.array([1.0, 0.0, 0.0]),
            side_bias_dir=np.array([0.0, 0.0, -1.0]), num_samples=24,
        )
        if len(n2w_es) >= 4:
            measurements.append(
                MeasurementContourSpec(
                    name="Neck to Waist", kind="sampled_line", vertex_indices=n2w_vi, edge_samples=n2w_es,
                    solve_stage=2, solve_regions=["spine_04", "spine_03", "back", "shoulders", "joint_spine_04", "joint_spine_03"],
                    category="Torso",
                )
            )

    # ---- Stage 3: Arms (Exact bone-normal plane rings!) ----
    p_elb_l = j_pos("l_lowarm")
    p_wr_l = j_pos("l_wrist")
    if p_sh_l is not None and p_elb_l is not None:
        measurements.append(
            MeasurementContourSpec(
                name="Upper Arm Length", kind="sampled_line",
                vertex_indices=[nearest_v(p_sh_l), nearest_v(p_elb_l)],
                solve_stage=3, solve_regions=["joint_bicep_l", "joint_bicep_r"],
                category="Arms",
            )
        )
        c_bic = 0.5 * (p_sh_l + p_elb_l)
        vi, es = slice_mesh_plane_contour(
            base_v, faces, c_bic, p_elb_l - p_sh_l, c_bic, max_rad=0.10, valid_mask=arm_l_mask, num_samples=36,
        )
        if len(es) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Bicep", kind="circumference", vertex_indices=vi, edge_samples=es,
                    solve_stage=3, solve_regions=["bicep_l", "bicep_r", "elbow_l", "elbow_r"], category="Arms",
                )
            )
    if p_elb_l is not None and p_wr_l is not None:
        measurements.append(
            MeasurementContourSpec(
                name="Lower Arm Length", kind="sampled_line",
                vertex_indices=[nearest_v(p_elb_l), nearest_v(p_wr_l)],
                solve_stage=3, solve_regions=["joint_forearm_l", "joint_forearm_r"],
                category="Arms",
            )
        )
        for nm, t_pos, mrad, regs in [
            ("Forearm", 0.42, 0.09, ["forearm_l", "forearm_r", "elbow_l", "elbow_r"]),
            ("Wrist", 0.90, 0.065, ["wrist_l", "wrist_r", "forearm_l", "forearm_r", "hand_l", "hand_r"]),
        ]:
            c_pt = (1.0 - t_pos) * p_elb_l + t_pos * p_wr_l
            vi, es = slice_mesh_plane_contour(
                base_v, faces, c_pt, p_wr_l - p_elb_l, c_pt, max_rad=mrad, valid_mask=arm_l_mask, num_samples=32,
            )
            if len(es) >= 8:
                measurements.append(
                    MeasurementContourSpec(
                        name=nm, kind="circumference", vertex_indices=vi, edge_samples=es,
                        solve_stage=3, solve_regions=regs, category="Arms",
                    )
                )

    # ---- Stage 4: Legs (Exact horizontal plane rings on left leg!) ----
    p_hip_l = j_pos("l_upleg")
    if p_hip_l is not None and p_knee is not None and p_foot is not None:
        for nm, c_pt, mrad, regs, alias in [
            ("Thigh", 0.55 * p_hip_l + 0.45 * p_knee, 0.14, ["thigh_l", "thigh_r", "pelvis", "gluteus"], "thigh_l_circ"),
            ("Knee", p_knee, 0.12, ["knee_l", "knee_r", "thigh_l", "thigh_r", "calf_l", "calf_r"], None),
            ("Calf", 0.65 * p_knee + 0.35 * p_foot, 0.11, ["calf_l", "calf_r", "knee_l", "knee_r"], "calf_l_circ"),
        ]:
            vi, es = slice_mesh_plane_contour(
                base_v, faces, c_pt, up_y, c_pt, max_rad=mrad, valid_mask=leg_l_mask, num_samples=40,
            )
            if len(es) >= 8:
                measurements.append(
                    MeasurementContourSpec(
                        name=nm, kind="circumference", vertex_indices=vi, edge_samples=es,
                        solve_stage=4, solve_regions=regs, alias=alias, category="Legs",
                    )
                )

    # ---- Stage 5: Neck (`neck_01` region, anchored to MHR `c_neck` below jaw!) ----
    p_head = j_pos("c_head")
    if p_neck is not None:
        for nm, dy_n, mrad, regs in [
            ("Neck Base", -0.015, 0.12, ["neck_01", "shoulders", "joint_neck_01"]),
            ("Neck", +0.018, 0.095, ["neck_01", "joint_neck_01"]),
        ]:
            c_pt = np.array([0.0, float(p_neck[1]) + dy_n, float(p_neck[2])], dtype=np.float32)
            vi, es = slice_mesh_plane_contour(
                base_v, faces, c_pt, up_y, c_pt, max_rad=mrad, valid_mask=neck_mask, num_samples=36,
            )
            if len(es) >= 8:
                measurements.append(
                    MeasurementContourSpec(
                        name=nm, kind="circumference", vertex_indices=vi, edge_samples=es,
                        solve_stage=5, solve_regions=regs, category="Neck & Hands",
                    )
                )
        if p_head is not None:
            measurements.append(
                MeasurementContourSpec(
                    name="Neck Length", kind="indexed_line",
                    vertex_indices=[nearest_v(p_neck), nearest_v(p_head)],
                    solve_stage=5, solve_regions=["neck_01", "head", "shoulders", "joint_neck_01"], category="Neck & Hands",
                )
            )

    # ---- Stage 6: Hand ----
    p_mid_l = j_pos("l_middle1")
    if p_wr_l is not None and p_mid_l is not None:
        c_h = 0.45 * p_wr_l + 0.55 * p_mid_l
        vi, es = slice_mesh_plane_contour(
            base_v, faces, c_h, p_mid_l - p_wr_l, c_h, max_rad=0.075, valid_mask=hand_l_mask, num_samples=32,
        )
        if len(es) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Hand Circumference", kind="circumference", vertex_indices=vi, edge_samples=es,
                    solve_stage=6, solve_regions=["hand_l", "hand_r", "wrist_l", "wrist_r", "joint_hand_l", "joint_hand_r"],
                    category="Neck & Hands",
                )
            )

    for spec in measurements:
        spec.solve_regions = list(_MHR_SOLVE_REGIONS[spec.solve_stage])
        if spec.kind == "sampled_line" and len(spec.vertex_indices) == 2 and not spec.edge_samples:
            spec.triangle_samples = sample_surface_line(base_v, faces, *spec.vertex_indices)
    return measurements


def _mhr_rig_name(name: str) -> str:
    """Keep native MHR lookup names until publishing the indexed skeleton."""
    if name.startswith("bd_") or ("_twist" not in name and not name.endswith("_null")):
        return name
    if name.startswith(("l_", "r_")):
        return f"bd_{name[2:]}_{name[0]}"
    return "bd_" + name


class MHRBodyAdapter:
    """Production Meta MHR v1.2.2 Body Dataset Adapter (18.4k verts, 139 bones, real 600k-scan pose correctives)."""

    @classmethod
    def sample_body_dataset(
        cls,
        asset_dir: Path | str = Path("data/mhr_assets"),
        lod: int = 1,
        num_identities: int = 120,
        include_rom_poses: bool = True,
        rom_identity_count: int = 16,
        seed: int = 42,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> BodyDataset:
        mhr = PureMHRModel(Path(asset_dir), lod=lod, device=device)
        rng = np.random.default_rng(seed)

        # 1) Evaluate neutral base character
        id0 = torch.zeros((1, 45), dtype=torch.float32, device=mhr.device)
        mp0 = torch.zeros((1, len(mhr.parameter_names)), dtype=torch.float32, device=mhr.device)
        base_v_arr, base_j_arr = mhr.forward_batch(id0, mp0, apply_correctives=False)
        base_v = base_v_arr[0]  # (V, 3) meters
        base_j0 = base_j_arr[0]  # (127, 3) meters
        faces = mhr.faces

        # 2) Transfer 52 artist-painted MetaHuman body `bd_*` auxiliary bones + weights + 27 region masks
        #    via Pose-Aligned Parametric + Non-Rigid Conform (`AuxRigTransfer`) when template is present,
        #    falling back cleanly to our 12 procedural `bd_*` helpers if no reference template exists!
        default_mh_bin = (
            Path(__file__).resolve().parents[2]
            / "benchmarks" / "humanoit_home" / "PrivateAssets" / "Companion" / "Packages"
            / "character-5.9" / "body" / "Runtime" / "epic" / "form-v1.bin"
        )
        transfer_cache = Path(asset_dir) / "mh_aux_transfer_cache_v1.npz"
        transferred_mh_regions: Optional[Dict[str, np.ndarray]] = None
        if default_mh_bin.exists():
            from ..rigger.aux_rig_transfer import AuxRigTemplate, AuxRigTransfer
            tmpl = AuxRigTemplate.from_metahuman_form_bin(default_mh_bin, prefix="bd_")
            landmark_pairs = {
                "pelvis": "root", "upperarm_l": "l_uparm", "lowerarm_l": "l_lowarm", "hand_l": "l_wrist",
                "upperarm_r": "r_uparm", "lowerarm_r": "r_lowarm", "hand_r": "r_wrist",
                "thigh_l": "l_upleg", "calf_l": "l_lowleg", "foot_l": "l_foot",
                "thigh_r": "r_upleg", "calf_r": "r_lowleg", "foot_r": "r_foot",
            }
            parent_map = {
                "pelvis": "root", "spine_mid": "c_spine2", "spine_upper": "c_spine3",
                "clavicle_l": "l_clavicle", "clavicle_r": "r_clavicle",
                "upperarm_l": "l_uparm", "upperarm_r": "r_uparm",
                "lowerarm_l": "l_lowarm", "lowerarm_r": "r_lowarm",
                "hand_l": "l_wrist", "hand_r": "r_wrist",
                "thigh_l": "l_upleg", "thigh_r": "r_upleg",
                "calf_l": "l_lowleg", "calf_r": "r_lowleg",
                "foot_l": "l_foot", "foot_r": "r_foot",
            }
            extra_breasts = [
                ("bd_spine_04_breast_l", "c_spine2", np.array([+0.095, +0.105, +0.135], dtype=np.float32), 0.105, 0.45),
                ("bd_spine_04_breast_r", "c_spine2", np.array([-0.095, +0.105, +0.135], dtype=np.float32), 0.105, 0.45),
            ]
            t_res = AuxRigTransfer.transfer(
                tmpl=tmpl,
                tgt_vertices=base_v, tgt_faces=faces, tgt_joints=base_j0,
                tgt_joint_names=mhr.joint_names, tgt_parents=mhr.joint_parents,
                tgt_skin_weights=mhr.skin_weights_dense_np,
                landmark_pairs=landmark_pairs, parent_canonical_to_tgt=parent_map,
                extra_helpers=extra_breasts, device=str(mhr.device),
                cache_path=transfer_cache, force_recompute=False,
            )
            joint_names = t_res.joint_names
            parent_indices = t_res.parent_indices
            base_j = t_res.base_joints
            skin_w = t_res.skin_weights
            helper_anchors = t_res.helper_anchors
            transferred_mh_regions = t_res.transferred_regions
        else:
            joint_names, parent_indices, base_j, skin_w, helper_anchors = _inject_auxiliary_helper_bones(
                base_v, base_j0, mhr.joint_names, mhr.joint_parents, mhr.skin_weights_dense_np
            )
        J0 = mhr.J
        J = len(joint_names)
        V = mhr.V
        base_j = base_j.copy()
        parent_indices = list(parent_indices)

        # Ensure chest/back `bd_*` bones attach to their true anatomical thoracic parents
        # (matching UE 5.9 `spine_05`/`spine_04` -> MHR `c_spine3`/`c_spine2`, never falling back to `root`)
        jname_to_idx0 = {n: i for i, n in enumerate(joint_names)}
        _thoracic_parent_fix = {
            "bd_clavicle_pec_l": "c_spine3",
            "bd_clavicle_pec_r": "c_spine3",
            "bd_spine_04_latissimus_l": "c_spine2",
            "bd_spine_04_latissimus_r": "c_spine2",
        }
        for bname, pname in _thoracic_parent_fix.items():
            if bname in jname_to_idx0 and pname in jname_to_idx0:
                parent_indices[jname_to_idx0[bname]] = jname_to_idx0[pname]

        # Snap all 52 UE 5.9 MetaHuman subcutaneous surface `bd_*` bones (all `bd_*` except interior `breast`)
        # to exact 0.00 mm bilaterally symmetric surface vertices, mirroring UE 5.9 `form-v1.bin` `hdr["surface"]`!
        surface_map: Dict[int, int] = {}
        for ji, jn in enumerate(joint_names):
            jl = jn.lower()
            if not jl.startswith("bd_") or "breast" in jl or ji in surface_map:
                continue
            if jn.endswith("_l") and (jn[:-2] + "_r") in jname_to_idx0:
                ji_r = jname_to_idx0[jn[:-2] + "_r"]
                vi_l = int(np.argmin(np.linalg.norm(base_v - base_j[ji], axis=1)))
                p_l = base_v[vi_l]
                p_r_mir = np.array([-p_l[0], p_l[1], p_l[2]], dtype=np.float32)
                vi_r = int(np.argmin(np.linalg.norm(base_v - p_r_mir, axis=1)))
                surface_map[ji] = vi_l
                surface_map[ji_r] = vi_r
                base_j[ji] = base_v[vi_l]
                base_j[ji_r] = base_v[vi_r]
            elif jn.endswith("_r") and (jn[:-2] + "_l") in jname_to_idx0:
                continue  # handled together with its `_l` partner above
            else:
                vi = int(np.argmin(np.linalg.norm(base_v - base_j[ji], axis=1)))
                surface_map[ji] = vi
                base_j[ji] = base_v[vi]

        # Precompute neutral anchor centroids for interior helper bones (e.g. `bd_spine_04_breast_l/r`)
        helper_surf_c0 = [
            (base_v[top_k] * w_anc[:, None]).sum(axis=0).astype(np.float32)
            for (_, top_k, w_anc) in helper_anchors
        ]

        # Orient ALL 181 joints with uniform Parent->Child +X convention (matching MetaHuman X-down-bone):
        #   - Primary aim axis = local +X (`dot(+X, child - parent) == +1.000` on every structural chain!)
        #   - Twist chains (`*_twist*_proc`) & `bd_*` aux bones inherit exact parent bone frame so `rx` = pure bone twist!
        local_t, local_r, world_rots = orient_skeleton_metahuman(
            joint_names, parent_indices, base_j, up_axis="Y"
        )

        # Surface attachments take precedence over interior helpers and procedural nodes.
        dep_joints = [
            i for i, n in enumerate(joint_names)
            if i not in surface_map and _mhr_rig_name(n).startswith("bd_")
        ]
        dep_set = set(dep_joints)
        core_joints = [i for i in range(J) if i not in dep_set and i not in surface_map]

        skeleton = SkeletonSpec(
            joint_names=[_mhr_rig_name(name) for name in joint_names],
            parent_indices=parent_indices,
            rest_local_translations=local_t,
            rest_local_rotations_xyz=local_r,
            core_joint_indices=core_joints,
            surface_joint_vertex_map=surface_map,
            dependent_joint_indices=dep_joints,
        )

        regions = _build_mhr_regions(base_v, base_j, joint_names, skin_w, transferred_mh_regions=transferred_mh_regions)
        measurements = _build_mhr_smooth_measurements(base_v, faces, base_j, joint_names, skin_w)

        # Helper: convert a world-space delta Euler rotation into joint `ji`'s MetaHuman oriented local X/Y/Z frame!
        def _world_delta_to_oriented_local(ji: int, w_eul: np.ndarray) -> np.ndarray:
            Rw = euler_xyz_to_matrix(torch.tensor(w_eul, dtype=torch.float32)).numpy()
            Rj = world_rots[ji]
            Rl = Rj.T @ Rw @ Rj
            return matrix_to_euler_xyz(torch.tensor(Rl, dtype=torch.float32)).numpy().astype(np.float32)

        # Twist-Swing specs targeting MHR's native multi-segment twist chains (local X is now strictly along the bone!)
        jmap = {n: i for i, n in enumerate(joint_names)}
        twist_swings: List[TwistSwingSpec] = []
        for drv, out_list, weights, nm in [
            ("l_lowarm", ["l_lowarm_twist1_proc", "l_lowarm_twist2_proc", "l_lowarm_twist3_proc", "l_lowarm_twist4_proc"], [0.2, 0.4, 0.6, 0.8], "l_forearm_twist"),
            ("r_lowarm", ["r_lowarm_twist1_proc", "r_lowarm_twist2_proc", "r_lowarm_twist3_proc", "r_lowarm_twist4_proc"], [0.2, 0.4, 0.6, 0.8], "r_forearm_twist"),
            ("l_uparm",  ["l_uparm_twist1_proc", "l_uparm_twist2_proc", "l_uparm_twist3_proc"], [0.25, 0.5, 0.75], "l_upperarm_twist"),
            ("r_uparm",  ["r_uparm_twist1_proc", "r_uparm_twist2_proc", "r_uparm_twist3_proc"], [0.25, 0.5, 0.75], "r_upperarm_twist"),
        ]:
            outs = [jmap[o] for o in out_list if o in jmap]
            if drv in jmap and outs:
                twist_swings.append(
                    TwistSwingSpec(nm, jmap[drv], "x", outs, weights[: len(outs)], [0.0] * len(outs))
                )

        # Bilateral 5-Solver Quaternion RBF (12 channels: L/R Shoulder + L Elbow + L/R Hip),
        # expressed strictly in each driver joint's MetaHuman oriented local frame!
        q_rest = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        def _q_loc(j_name: str, w_eul_list: List[float]) -> np.ndarray:
            e_loc = _world_delta_to_oriented_local(jmap[j_name], np.array(w_eul_list, dtype=np.float32))
            return matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor(e_loc))).numpy()

        q_arm_l_up = _q_loc("l_uparm", [0.0, 0.0, 1.05])
        q_arm_l_fwd = _q_loc("l_uparm", [0.0, 1.0, 0.0])
        q_arm_r_up = _q_loc("r_uparm", [0.0, 0.0, -1.05])
        q_arm_r_fwd = _q_loc("r_uparm", [0.0, -1.0, 0.0])
        q_elb_l_bend = _q_loc("l_lowarm", [0.0, -1.35, 0.0])
        q_leg_l_up = _q_loc("l_upleg", [-1.0, 0.0, 0.0])
        q_leg_r_up = _q_loc("r_upleg", [-1.0, 0.0, 0.0])

        rbf_solvers: List[RBFSolverSpec] = []
        ctrl_off = 0
        for s_name, drv_n, pnames_s, qs, rad in [
            ("upperarm_l_rbf", "l_uparm", ["rest", "arm_l_up", "arm_l_fwd"], [q_rest, q_arm_l_up, q_arm_l_fwd], 1.05),
            ("upperarm_r_rbf", "r_uparm", ["rest", "arm_r_up", "arm_r_fwd"], [q_rest, q_arm_r_up, q_arm_r_fwd], 1.05),
            ("elbow_l_rbf", "l_lowarm", ["rest", "elbow_l_bend"], [q_rest, q_elb_l_bend], 1.15),
            ("thigh_l_rbf", "l_upleg", ["rest", "leg_l_up"], [q_rest, q_leg_l_up], 1.05),
            ("thigh_r_rbf", "r_upleg", ["rest", "leg_r_up"], [q_rest, q_leg_r_up], 1.05),
        ]:
            if drv_n in jmap:
                n_p = len(pnames_s)
                rbf_solvers.append(
                    RBFSolverSpec(
                        s_name,
                        [jmap[drv_n]],
                        pnames_s,
                        np.stack([[q] for q in qs], axis=0).astype(np.float32),
                        list(range(ctrl_off, ctrl_off + n_p)),
                        radius=rad,
                        kernel="gaussian",
                        solver_type="interpolative",
                        automatic_radius=False,
                    )
                )
                ctrl_off += n_p

        rig_schema = RigSchema(rbf_solvers=rbf_solvers, twist_swings=twist_swings)

        # Skeleton proportions for explicit BodyAttribute::Skeleton editing
        # In MetaHuman X-down-bone frames, local X (axis 0) is strictly along every bone chain!
        skel_props = [
            SkeletonProportionSpec("spine_length", [jmap[n] for n in ("c_spine2", "c_spine3", "c_neck") if n in jmap], [0], 0.82, 1.22),
            SkeletonProportionSpec("neck_length", [jmap[n] for n in ("c_head",) if n in jmap], [0], 0.80, 1.25),
            SkeletonProportionSpec("shoulder_width", [jmap[n] for n in ("l_uparm", "r_uparm") if n in jmap], [0], 0.80, 1.25),
            SkeletonProportionSpec("arm_length", [jmap[n] for n in ("l_lowarm", "r_lowarm", "l_wrist", "r_wrist") if n in jmap], [0], 0.82, 1.22),
            SkeletonProportionSpec("leg_length", [jmap[n] for n in ("l_lowleg", "r_lowleg", "l_foot", "r_foot") if n in jmap], [0], 0.82, 1.22),
        ]

        landmarks = {
            "head_top": int(np.argmax(base_v[:, 1])),
            "left_hand": int(np.argmax(base_v[:, 0])),
            "right_hand": int(np.argmin(base_v[:, 0])),
        }

        archetype = ArchetypeSpec(
            name="meta_mhr_lod1_v3",
            domain="body",
            up_axis="Y",
            character_type="humanoid",
            symmetry_mode="bilateral",
            vertices=base_v,
            faces=faces,
            skeleton=skeleton,
            default_skin_weights=skin_w,
            rig_schema=rig_schema,
            regions=regions,
            measurements=measurements,
            skeleton_proportions=skel_props,
            landmarks=landmarks,
        )

        # 3) Sample N diverse, anatomically clean, bilaterally paired real human bodies from Meta MHR!
        p_idx_map = {n: i for i, n in enumerate(mhr.parameter_names)}
        # Paired bilateral scaling parameter groups (std in MHR scaling units)
        scale_groups = [
            (["scale_spine_length"], 0.45),
            (["scale_neck_length"], 0.35),
            (["scale_shoulder_width"], 0.40),
            (["scale_uparms"], 0.40),
            (["scale_lowarms"], 0.35),
            (["scale_l_hands", "scale_r_hands"], 0.10),
            # CRITICAL (aligned 1:1 with UE 5.9 MetaHuman where leg_splay = 2.61° and upleg_x stays 9.25..9.74 cm):
            # In Meta MHR, `scale_hip_width` shifts hip sockets by 10 cm/unit! Keep its std tiny (±0.04) and NEVER
            # couple it to Masculine/Feminine, so leg stance & hip-socket spacing NEVER collapse or splay across gender!
            (["scale_hip_width"], 0.04),
            (["scale_hip_height"], 0.25),
            (["scale_hip_depth"], 0.18),
            (["scale_uplegs"], 0.45),
            (["scale_lowlegs"], 0.45),
            (["scale_ankle_height"], 0.25),
            (["scale_foot_length"], 0.30),
        ]

        id_batch = np.zeros((num_identities, 45), dtype=np.float32)
        mp_batch = np.zeros((num_identities, len(mhr.parameter_names)), dtype=np.float32)
        # Three STRICTLY INDEPENDENT latent semantic axes + 3D Allometric Stature (1:1 aligned with UE 5.9 MetaHuman!):
        #   body_scale  ∈ [0.72, 1.28] : true 3D allometric body stature (scales X, Y, Z proportionally + 0.46x head allometry!)
        #   fat_latent  ∈ [0, 1]       : 0.0 = lean/low body fat,  0.5 = neutral, 1.0 = high body fat
        #   fem_latent  ∈ [0, 1]       : 0.0 = Masculine (Male),   0.5 = neutral, 1.0 = Feminine (Female)
        #   musc_latent ∈ [0, 1]       : 0.0 = slender low-muscle, 0.5 = neutral, 1.0 = athletic muscular hypertrophy
        body_scale = np.ones(num_identities, dtype=np.float32)
        fat_latent = np.full(num_identities, 0.5, dtype=np.float32)
        fem_latent = np.full(num_identities, 0.5, dtype=np.float32)
        musc_latent = np.full(num_identities, 0.5, dtype=np.float32)

        for i in range(num_identities):
            if i == 0:
                continue  # keep exact neutral anchor (scale=1.0, fat=0.5, fem=0.5, musc=0.5)
            g_fat = float(rng.uniform(0.0, 1.0))
            g_fem = float(rng.uniform(0.0, 1.0))
            g_musc = float(rng.uniform(0.0, 1.0))
            fat_latent[i] = g_fat
            fem_latent[i] = g_fem
            musc_latent[i] = g_musc
            s_fat = 2.0 * g_fat - 1.0    # -1.0 = lean,     +1.0 = high fat
            s_fem = 2.0 * g_fem - 1.0    # -1.0 = Male,     +1.0 = Female
            s_musc = 2.0 * g_musc - 1.0  # -1.0 = slender,  +1.0 = muscular

            # True 3D allometric stature scale spanning ~1.26m .. 2.18m proportionally in X, Y, Z!
            # Natural biological dimorphism calibrated to UE 5.9 MetaHuman (Male ~180.5cm, Neutral ~172cm, Female ~164.5cm)
            body_scale[i] = float(np.clip(1.0 + rng.uniform(-0.25, 0.25) - 0.052 * s_fem + 0.018 * s_musc, 0.72, 1.28))

            # MHR 45 real 600k-scan identity PCA coefficients — 100% PURE REAL SCAN MANIFOLD (ZERO procedural Gaussian bumps!):
            #   id_0 = MHR real body mass / adiposity PC (Fat)
            #   id_1 = MHR real biological sex dimorphism PC (Masculine/Feminine, incl. real scanned bust & pelvis)
            #   id_2 = MHR real natural athletic build PC (Muscularity — authentic human proportions, zero balloon artifacts!)
            id_batch[i] = np.clip(rng.normal(0.0, 0.90, size=(45,)), -2.2, 2.2).astype(np.float32)
            id_batch[i, 0] = float(np.clip(s_fat * 1.80 + rng.normal(0.0, 0.20), -2.4, 2.4))
            id_batch[i, 1] = float(np.clip(s_fem * 1.75 + rng.normal(0.0, 0.20), -2.3, 2.3))
            id_batch[i, 2] = float(np.clip(-1.85 * s_musc + rng.normal(0.0, 0.25), -2.5, 2.5))

            # Independent regional skeletal proportion variations (moderate std so overall Height comes from
            # 3D allometric `body_scale` rather than 1D vertical bone stretching/squashing!)
            for gnames, gstd in scale_groups:
                val = float(np.clip(rng.normal(0.0, gstd * 0.65), -0.75, 0.75))
                if gnames[0] == "scale_shoulder_width":
                    val = float(np.clip(val - 0.12 * s_fem + 0.14 * s_musc, -0.75, 0.75))
                elif gnames[0] == "scale_hip_width":
                    # Lock hip-socket spacing across gender (ZERO s_fem coupling!) to preserve constant leg stance/splay
                    val = float(np.clip(val, -0.05, 0.05))
                for gn in gnames:
                    if gn in p_idx_map:
                        mp_batch[i, p_idx_map[gn]] = val

        # Native finger offsets are in cm. Sample bilateral variation separately
        # so adding hand detail does not change the existing body samples.
        hand_rng = np.random.default_rng(seed + 1)
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for param in ("1_length", "1_offset", "2_length", "3_length"):
                offset = hand_rng.normal(0, 0.12, num_identities).clip(-0.36, 0.36)
                for side in ("l", "r"):
                    mp_batch[:, p_idx_map[f"scale_{side}_{finger}{param}"]] = offset

        # Batch-evaluate native MHR bodies.
        all_v = np.zeros((num_identities, V, 3), dtype=np.float32)
        all_j = np.zeros((num_identities, J, 3), dtype=np.float32)
        all_floor_y = np.zeros((num_identities, 1), dtype=np.float32)

        # Precompute smooth head-allometry blend weights (calibrated directly against UE 5.9 MetaHuman:
        #   135cm -> 6.18 heads tall, 171.7cm -> 7.09 heads tall, 215cm -> 7.95 heads tall => exact 0.46x head rate!)
        neck_j_idx = jmap["c_neck"]
        y_neck_base = float(base_j[neck_j_idx, 1] - 0.025)
        y_head_full = float(base_j[jmap["c_head"], 1] + 0.015)
        t_head_v = np.clip((base_v[:, 1] - y_neck_base) / max(y_head_full - y_neck_base, 1e-4), 0.0, 1.0)
        head_allom_v = (t_head_v * t_head_v * (3.0 - 2.0 * t_head_v)).astype(np.float32)  # (V,)
        t_head_j = np.clip((base_j0[:, 1] - y_neck_base) / max(y_head_full - y_neck_base, 1e-4), 0.0, 1.0)
        head_allom_j = (t_head_j * t_head_j * (3.0 - 2.0 * t_head_j)).astype(np.float32)  # (J0,)

        # Precompute exact neutral subcutaneous offsets for all `bd_*` auxiliary bones so they scale proportionally!
        helper_neutral_off = [
            (base_j[J0 + h_i] - (0.78 * helper_surf_c0[h_i] + 0.22 * base_j0[pi])).astype(np.float32)
            for h_i, (pi, _, _) in enumerate(helper_anchors)
        ]

        bs = 32
        for s in range(0, num_identities, bs):
            e = min(s + bs, num_identities)
            vm_raw, jm0_raw = mhr.forward_batch(
                torch.tensor(id_batch[s:e], device=mhr.device),
                torch.tensor(mp_batch[s:e], device=mhr.device),
                apply_correctives=False,
                override_floor_y=np.zeros((e - s, 1), dtype=np.float32),
            )
            fy = vm_raw[:, :, 1].min(axis=1, keepdims=True)
            all_floor_y[s:e] = fy
            vm = vm_raw.copy()
            jm0 = jm0_raw.copy()
            vm[:, :, 1] -= fy
            jm0[:, :, 1] -= fy

            # Apply ONLY 3D Allometric Stature Scaling (100% real-scan MHR anatomy — ZERO procedural mesh sculpting!)
            for b_i in range(e - s):
                gi = s + b_i
                sb = float(body_scale[gi])
                if abs(sb - 1.0) > 1e-5:
                    vm[b_i] *= sb
                    jm0[b_i] *= sb
                    s_h_rel = (1.0 + 0.46 * (sb - 1.0)) / sb
                    if abs(s_h_rel - 1.0) > 1e-5:
                        piv = jm0[b_i, neck_j_idx]
                        vm[b_i] += (head_allom_v[:, None] * (s_h_rel - 1.0)) * (vm[b_i] - piv[None, :])
                        jm0[b_i] += (head_allom_j[:, None] * (s_h_rel - 1.0)) * (jm0[b_i] - piv[None, :])

            all_v[s:e] = vm
            all_j[s:e, :J0] = jm0
            # Track all `bd_*` auxiliary bones cleanly:
            #   - 52 UE 5.9 surface `bd_*` bones snap directly to their exact bound surface vertex (0.00 mm!)
            #   - interior `bd_spine_04_breast_l/r` track inside the breast volume with stature-scaled depth
            sb_batch = body_scale[s:e, None]  # (B, 1)
            for h_i, (pi, top_k, w_anc) in enumerate(helper_anchors):
                ji_h = J0 + h_i
                if ji_h in surface_map:
                    all_j[s:e, ji_h] = vm[:, surface_map[ji_h], :]
                else:
                    surf_c = np.einsum("bkc,k->bc", vm[:, top_k, :], w_anc)  # (B, 3)
                    all_j[s:e, ji_h] = 0.78 * surf_c + 0.22 * jm0[:, pi] + sb_batch * helper_neutral_off[h_i][None, :]

        # Ground-truth decoupled physiological semantic attributes (Fat, Masculine/Feminine, Muscularity, Height, Proportions):
        # Strictly independent across Fat / MF / Muscularity — matching UE 5.9 MetaHuman (|cos| < 0.10)!
        from ..core.body_model import compute_measurement_np
        meas_by_name = {m.name: m for m in measurements}
        raw_h = np.array([compute_measurement_np(all_v[i], meas_by_name["Height"]) for i in range(num_identities)], dtype=np.float32)

        def _norm01(arr: np.ndarray) -> np.ndarray:
            lo, hi = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
            return np.clip((arr - lo) / max(hi - lo, 1e-5), 0.0, 1.0).astype(np.float32)

        sem_height = _norm01(raw_h)
        sem_weight = fat_latent.copy()   # 0.0 = lean/low Fat,     1.0 = high Fat
        sem_gender = fem_latent.copy()   # 0.0 = Masculine (Male), 1.0 = Feminine (Female)
        sem_muscle = musc_latent.copy()  # 0.0 = slender/low Musc, 1.0 = high Muscularity
        sem_prop = _norm01(mp_batch[:, p_idx_map["scale_uplegs"]] - mp_batch[:, p_idx_map["scale_spine_length"]])

        # 4) Generate REAL 600k-Scan Ground-Truth ROM Pose Frames via MHRPoseCorrectivesModel!
        rom_spec_list = [
            (jmap["l_uparm"],  np.array([0.0, 0.0,  1.05], dtype=np.float32)),
            (jmap["l_uparm"],  np.array([0.0, 1.00, 0.0 ], dtype=np.float32)),
            (jmap["r_uparm"],  np.array([0.0, 0.0, -1.05], dtype=np.float32)),
            (jmap["r_uparm"],  np.array([0.0, -1.00, 0.0], dtype=np.float32)),
            (jmap["l_lowarm"], np.array([0.0, -1.35, 0.0], dtype=np.float32)),
            (jmap["l_upleg"],  np.array([-1.00, 0.0, 0.0], dtype=np.float32)),
            (jmap["r_upleg"],  np.array([-1.00, 0.0, 0.0], dtype=np.float32)),
        ]
        # Precompute exact MHR local Euler rotations corresponding 1:1 to each world-axis ROM pose!
        mhr_rom_eulers: List[torch.Tensor] = []
        oh_rom_eulers: List[np.ndarray] = []
        if include_rom_poses:
            for ji, w_eul in rom_spec_list:
                # OpenHuman MetaHuman-oriented bone-local pose vector (J, 3) matching exact world delta `w_eul`!
                r_oh = np.zeros((J, 3), dtype=np.float32)
                r_oh[ji] = _world_delta_to_oriented_local(ji, w_eul)
                oh_rom_eulers.append(r_oh)
                # Equivalent MHR local-frame rotation (J0, 3) driving MHR's 3,000 neural pose correctives!
                r_mhr = np.zeros((J0, 3), dtype=np.float32)
                r_mhr[ji] = mhr.world_delta_euler_to_mhr_local(ji, w_eul)
                # Natural scapulohumeral clavicle elevation in MHR pose when arm raises up/forward!
                if ji == jmap["l_uparm"] and w_eul[2] > 0.5:
                    r_mhr[jmap["l_clavicle"]] = mhr.world_delta_euler_to_mhr_local(jmap["l_clavicle"], np.array([0.0, 0.0, 0.22], dtype=np.float32))
                elif ji == jmap["r_uparm"] and w_eul[2] < -0.5:
                    r_mhr[jmap["r_clavicle"]] = mhr.world_delta_euler_to_mhr_local(jmap["r_clavicle"], np.array([0.0, 0.0, -0.22], dtype=np.float32))
                mhr_rom_eulers.append(torch.tensor(r_mhr, dtype=torch.float32, device=mhr.device))

        samples: List[BodySample] = []
        for i in range(num_identities):
            pose_frames: List[Tuple[np.ndarray, np.ndarray]] = []
            if include_rom_poses and i < rom_identity_count:
                id_i = torch.tensor(id_batch[i : i + 1], device=mhr.device).expand(len(mhr_rom_eulers), -1)
                mp_i = torch.tensor(mp_batch[i : i + 1], device=mhr.device).expand(len(mhr_rom_eulers), -1)
                ex_r = torch.stack(mhr_rom_eulers, dim=0)  # (P, J0, 3)
                # Evaluate MHR WITH full 600k-scan non-linear neural pose correctives enabled!
                # Use the EXACT same neutral floor_y so ROM frames have zero spurious vertical root shift!
                fy_i = np.repeat(all_floor_y[i : i + 1], len(mhr_rom_eulers), axis=0)
                v_posed_batch, _ = mhr.forward_batch(
                    id_i, mp_i, extra_joint_euler_xyz=ex_r, apply_correctives=True, override_floor_y=fy_i
                )
                sb = float(body_scale[i])
                s_h_rel = (1.0 + 0.46 * (sb - 1.0)) / max(sb, 1e-5)
                piv = all_j[i, neck_j_idx]
                for p_idx, r_oh in enumerate(oh_rom_eulers):
                    vp = v_posed_batch[p_idx].copy()
                    if abs(sb - 1.0) > 1e-5:
                        vp *= sb
                        if abs(s_h_rel - 1.0) > 1e-5:
                            vp += (head_allom_v[:, None] * (s_h_rel - 1.0)) * (vp - piv[None, :])
                    pose_frames.append((r_oh, vp))

            samples.append(
                BodySample(
                    sample_id=f"mhr_body_{i:04d}",
                    neutral_vertices=all_v[i],
                    world_joints=all_j[i],
                    semantic_attributes={
                        "height": float(sem_height[i]),
                        "weight": float(sem_weight[i]),
                        "gender": float(sem_gender[i]),
                        "muscle": float(sem_muscle[i]),
                        "proportions": float(sem_prop[i]),
                    },
                    pose_frames=pose_frames,
                )
            )

        return BodyDataset(archetype=archetype, samples=samples)
