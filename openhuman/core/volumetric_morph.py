"""Volumetric morphing, neck seam adaptation, and deformation transfer.

Mirrors MetaHuman RigMorphModule (3D volumetric transfer of head/body edits to
eyeballs, teeth, eyelashes, internal joints), AdaptNeckSeam (Laplacian ring
relaxation across the head-body seam), and gradient-domain Deformation Transfer
for propagating non-parametric sculpted details into expressions.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import scipy.sparse
import scipy.sparse.linalg


class VolumetricGridMorpher:
    """Smooth 3D volumetric warp field from source_start -> source_end.

    Uses regularized Thin-Plate Spline (TPS, phi(r) = r) over a subsampled control cage
    to smoothly warp arbitrary 3D points (eyeballs, teeth, eyelashes, internal joints)
    without requiring shared mesh topology.
    """

    def __init__(
        self,
        source_start: np.ndarray,  # (V, 3)
        source_end: np.ndarray,  # (V, 3)
        max_control_points: int = 384,
        regularization: float = 1e-4,
    ):
        V = source_start.shape[0]
        if V > max_control_points:
            # Deterministic farthest-point / strided sampling for uniform spatial coverage
            step = max(1, V // max_control_points)
            idx = np.arange(0, V, step)[:max_control_points]
        else:
            idx = np.arange(V)

        ctrl = source_start[idx].astype(np.float64)  # (M, 3)
        disp = (source_end[idx] - source_start[idx]).astype(np.float64)  # (M, 3)
        M = ctrl.shape[0]

        # Pairwise Euclidean distance matrix K_ij = ||c_i - c_j||
        diff = ctrl[:, None, :] - ctrl[None, :, :]
        K = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
        K += np.eye(M) * regularization

        P = np.hstack([np.ones((M, 1)), ctrl])  # (M, 4)
        top = np.hstack([K, P])
        bot = np.hstack([P.T, np.zeros((4, 4))])
        A = np.vstack([top, bot])
        rhs = np.vstack([disp, np.zeros((4, 3))])

        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.ctrl = ctrl  # (M, 3)
        self.weights = sol[:M]  # (M, 3)
        self.affine = sol[M:]  # (4, 3)

    def morph_points(self, points: np.ndarray, mask_weights: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply volumetric warp to arbitrary 3D points (K, 3)."""
        pts = np.asarray(points, dtype=np.float64)
        diff = pts[:, None, :] - self.ctrl[None, :, :]
        K = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)  # (K, M)
        P = np.hstack([np.ones((pts.shape[0], 1)), pts])  # (K, 4)
        delta = K @ self.weights + P @ self.affine
        if mask_weights is not None:
            delta = delta * np.asarray(mask_weights, dtype=np.float64).reshape(-1, 1)
        return (pts + delta).astype(np.float32)

    def morph_rigid_part(self, points: np.ndarray) -> np.ndarray:
        """Apply best-fit rigid + uniform scale transform (for rigid eyeballs/teeth)."""
        warped = self.morph_points(points)
        src_c = points.mean(axis=0)
        dst_c = warped.mean(axis=0)
        X = (points - src_c).astype(np.float64)
        Y = (warped - dst_c).astype(np.float64)
        # Procrustes similarity transform
        H = X.T @ Y
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        scale = float(np.sum(S) / (np.sum(X * X) + 1e-12))
        out = (scale * (X @ R.T) + dst_c).astype(np.float32)
        return out


def build_vertex_adjacency(num_vertices: int, faces: np.ndarray) -> List[List[int]]:
    """Build 1-ring neighbor list from triangle faces (F, 3)."""
    adj = [set() for _ in range(num_vertices)]
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        adj[i0].update((i1, i2))
        adj[i1].update((i0, i2))
        adj[i2].update((i0, i1))
    return [sorted(s) for s in adj]


def adapt_neck_seam(
    vertices: np.ndarray,
    faces: np.ndarray,
    seam_vertices: List[int],
    rings: int = 4,
    iterations: int = 12,
    laplacian_weight: float = 0.5,
    lock_vertices: Optional[List[int]] = None,
) -> np.ndarray:
    """Smoothly relax a ring band around the neck seam (mirrors BodyShapeEditor::AdaptNeckSeam)."""
    if not seam_vertices:
        return vertices.copy()

    V = vertices.shape[0]
    adj = build_vertex_adjacency(V, faces)

    # BFS expand rings around seam
    band = set(seam_vertices)
    frontier = set(seam_vertices)
    for _ in range(rings):
        nxt = set()
        for v in frontier:
            for nb in adj[v]:
                if nb not in band:
                    nxt.add(nb)
        band.update(nxt)
        frontier = nxt

    pinned = set(lock_vertices or [])
    free_verts = [v for v in band if v not in pinned]

    out = vertices.astype(np.float64).copy()
    for _ in range(iterations):
        nxt_pos = out.copy()
        for v in free_verts:
            nbs = adj[v]
            if not nbs:
                continue
            avg = out[nbs].mean(axis=0)
            nxt_pos[v] = (1.0 - laplacian_weight) * out[v] + laplacian_weight * avg
        out = nxt_pos
    return out.astype(np.float32)


def deformation_transfer(
    src_neutral: np.ndarray,  # (V, 3)
    src_deformed: np.ndarray,  # (V, 3)
    tgt_neutral: np.ndarray,  # (V, 3)
    faces: np.ndarray,  # (F, 3)
    anchor_weight: float = 1e-2,
) -> np.ndarray:
    """Transfer an expression/pose deformation from source neutral->deformed onto target neutral.

    Uses Sumner & Popovic triangle deformation-gradient transfer (Poisson least-squares solve),
    preserving local surface orientation & stretch on out-of-distribution sculpted faces/bodies.
    """
    V = src_neutral.shape[0]
    F = faces.shape[0]

    def tri_frame(verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        n = np.cross(e1, e2)
        n_norm = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(np.sqrt(n_norm), 1e-6)
        # 3x3 frame [e1, e2, n]
        M = np.stack([e1, e2, n], axis=-1)  # (F, 3, 3)
        return M, np.maximum(n_norm[:, 0], 1e-8)

    M_src0, _ = tri_frame(src_neutral.astype(np.float64))
    M_src1, _ = tri_frame(src_deformed.astype(np.float64))
    M_tgt0, areas = tri_frame(tgt_neutral.astype(np.float64))

    # Source deformation gradient per triangle: S_f = M_src1 @ inv(M_src0)
    eye3 = np.eye(3)[None, :, :] * 1e-8
    M_src0_inv = np.linalg.inv(M_src0 + eye3)
    S = np.einsum("fij,fjk->fik", M_src1, M_src0_inv)  # (F, 3, 3)

    # Target deformed edges should match S @ e1_tgt0 and S @ e2_tgt0
    e1_tgt_desired = np.einsum("fij,fj->fi", S, M_tgt0[:, :, 0])  # (F, 3)
    e2_tgt_desired = np.einsum("fij,fj->fi", S, M_tgt0[:, :, 1])  # (F, 3)

    # Build sparse edge incidence system: (v1 - v0) = e1_des, (v2 - v0) = e2_des, plus weak anchor to tgt_neutral
    rows = []
    cols = []
    vals = []
    rhs = np.zeros((2 * F + V, 3), dtype=np.float64)
    w_area = np.sqrt(areas / (areas.mean() + 1e-8))

    for f_idx in range(F):
        w = w_area[f_idx]
        i0, i1, i2 = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
        r1 = 2 * f_idx
        rows.extend([r1, r1])
        cols.extend([i0, i1])
        vals.extend([-w, w])
        rhs[r1] = w * e1_tgt_desired[f_idx]

        r2 = 2 * f_idx + 1
        rows.extend([r2, r2])
        cols.extend([i0, i2])
        vals.extend([-w, w])
        rhs[r2] = w * e2_tgt_desired[f_idx]

    w_anc = float(np.sqrt(anchor_weight))
    base_row = 2 * F
    for v_idx in range(V):
        rows.append(base_row + v_idx)
        cols.append(v_idx)
        vals.append(w_anc)
        rhs[base_row + v_idx] = w_anc * tgt_neutral[v_idx]

    A = scipy.sparse.csc_matrix((vals, (rows, cols)), shape=(2 * F + V, V))
    AtA = (A.T @ A).tocsc()
    Atb = A.T @ rhs
    sol = scipy.sparse.linalg.spsolve(AtA, Atb)
    return sol.astype(np.float32)
