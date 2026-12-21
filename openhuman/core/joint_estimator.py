"""Two-stage sparse JointEstimator (mirrors MetaHuman BodyJointEstimator).

Computes world joint positions directly from canonical mesh vertices via:
    J_world = (V^T @ M_jv @ M_jj)^T   (equivalently M_jj^T @ M_jv^T @ V)
where:
- M_jv (V x J) maps surface vertices -> core & surface joints
  (surface joints have a single entry 1.0 on their bound surface vertex)
- M_jj (J x J) maps core/surface joints -> dependent helper joints (e.g. midpoints/offsets)
Followed by Shortest-Arc orientation alignment (fix_joint_orients).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import scipy.optimize
import torch

from .skinning import fix_joint_orients
from .specs import SkeletonSpec


@dataclass
class JointEstimator:
    """Sparse linear joint regressor from canonical mesh vertices to world joint transforms."""

    vertex_joint_matrix: np.ndarray  # (V, J) float32 sparse-structured
    joint_joint_matrix: np.ndarray  # (J, J) float32 sparse-structured
    core_joints: List[int]
    surface_joints: List[int]
    dependent_joints: List[int]

    def estimate_world_positions(self, vertices: np.ndarray) -> np.ndarray:
        """Predict world joint positions (J, 3) from mesh vertices (V, 3)."""
        # (J, V) @ (V, 3) -> (J, 3)
        base_j = self.vertex_joint_matrix.T @ vertices  # (J, 3)
        return (self.joint_joint_matrix.T @ base_j).astype(np.float32)

    def estimate_world_positions_torch(self, vertices: torch.Tensor) -> torch.Tensor:
        """Differentiable PyTorch joint prediction (..., J, 3) from vertices (..., V, 3)."""
        combined = torch.tensor(
            (self.vertex_joint_matrix @ self.joint_joint_matrix).T,
            dtype=vertices.dtype,
            device=vertices.device,
        )  # (J, V)
        return torch.einsum("jv,...vc->...jc", combined, vertices)

    def estimate_local_bind_pose(
        self,
        skeleton: SkeletonSpec,
        target_vertices: np.ndarray,
        archetype_vertices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate (local_translations, local_rotations_xyz, world_positions) for a new character mesh."""
        world_pos = self.estimate_world_positions(target_vertices)
        local_t, local_r = fix_joint_orients(skeleton, world_pos, target_vertices, archetype_vertices)
        return local_t, local_r, world_pos

    @classmethod
    def fit(
        cls,
        vertices_dataset: np.ndarray,  # (N, V, 3)
        joints_world_dataset: np.ndarray,  # (N, J, 3)
        skeleton: SkeletonSpec,
        k_nearest_vertices: int = 24,
        ridge_lambda: float = 1e-3,
    ) -> "JointEstimator":
        """Train sparse non-negative affine M_jv and M_jj from aligned (V_i, J_i) pairs.

        - Surface joints (in skeleton.surface_joint_vertex_map): exact 1.0 weight on bound vertex.
        - Core joints: non-negative sum-to-1 weights over k nearest vertices (convex hull inside body!).
        - Dependent joints: linear combination of parent & sibling core joints.
        """
        N, V, _ = vertices_dataset.shape
        J = skeleton.num_joints
        mean_v = vertices_dataset.mean(axis=0)  # (V, 3)
        mean_j = joints_world_dataset.mean(axis=0)  # (J, 3)

        M_jv = np.zeros((V, J), dtype=np.float32)
        M_jj = np.eye(J, dtype=np.float32)

        surface_map = skeleton.surface_joint_vertex_map
        dep_set = set(skeleton.dependent_joint_indices)
        core_set = (
            set(skeleton.core_joint_indices)
            if skeleton.core_joint_indices
            else {j for j in range(J) if j not in surface_map and j not in dep_set}
        )

        # 1) Surface joints: exact 1.0 vertex attachment
        for j_idx, v_idx in surface_map.items():
            M_jv[v_idx, j_idx] = 1.0

        # 2) Core joints: non-negative constrained least squares on k nearest vertices
        for j_idx in sorted(core_set):
            dists = np.linalg.norm(mean_v - mean_j[j_idx], axis=1)
            k = min(k_nearest_vertices, V)
            cand_v = np.argsort(dists)[:k]

            # Solve min || sum_c w_c * V_{i, cand[c]} - J_{i, j} ||^2 + λ ||w||^2  s.t. w >= 0, sum(w) = 1
            A = vertices_dataset[:, cand_v, :].transpose(0, 2, 1).reshape(N * 3, k)  # (3N, k)
            b = joints_world_dataset[:, j_idx, :].reshape(N * 3)  # (3N,)

            # Append soft affine sum-to-1 constraint & tiny ridge
            sum_weight = float(np.sqrt(N) * 10.0)
            A_aug = np.vstack([A, np.full((1, k), sum_weight), np.sqrt(ridge_lambda) * np.eye(k)])
            b_aug = np.concatenate([b, np.array([sum_weight]), np.zeros(k)])
            w, _ = scipy.optimize.nnls(A_aug, b_aug)
            if w.sum() > 1e-8:
                w = w / w.sum()
            else:
                w = np.full(k, 1.0 / k)
            M_jv[cand_v, j_idx] = w.astype(np.float32)

        # 3) Dependent joints: regress from core/surface joints (parent + nearest core joints)
        base_predicted = np.einsum("nvc,vj->njc", vertices_dataset, M_jv)  # (N, J, 3)
        anchor_joints = sorted(core_set | set(surface_map.keys()))
        for j_idx in sorted(dep_set):
            # MHR shaft nodes follow their two structural endpoints only.
            name = skeleton.joint_names[j_idx]
            if name.startswith("bd_") and "twist" in name:
                p = skeleton.parent_indices[j_idx]
                parent = skeleton.joint_names[p]
                distal = {"uparm": "lowarm", "lowarm": "wrist", "upleg": "lowleg",
                          "lowleg": "foot", "neck": "head"}.get(parent[2:])
                if distal and parent[:2] + distal in skeleton.joint_names:
                    end = skeleton.joint_names.index(parent[:2] + distal)
                    axis = mean_j[end] - mean_j[p]
                    alpha = np.clip((mean_j[j_idx] - mean_j[p]) @ axis / (axis @ axis), 0, 1)
                    M_jj[:, j_idx] = 0
                    M_jj[p, j_idx], M_jj[end, j_idx] = 1 - alpha, alpha
                    continue
            if not anchor_joints:
                continue
            # Pick parent + up to 4 closest anchor joints
            dists = np.linalg.norm(mean_j[anchor_joints] - mean_j[j_idx], axis=1)
            nearest = [anchor_joints[i] for i in np.argsort(dists)[: min(4, len(anchor_joints))]]
            p = skeleton.parent_indices[j_idx]
            if p >= 0 and p in anchor_joints and p not in nearest:
                nearest = [p] + nearest[:-1]

            A = base_predicted[:, nearest, :].transpose(0, 2, 1).reshape(N * 3, len(nearest))
            b = joints_world_dataset[:, j_idx, :].reshape(N * 3)
            k = len(nearest)
            sum_weight = float(np.sqrt(N) * 10.0)
            A_aug = np.vstack([A, np.full((1, k), sum_weight), np.sqrt(ridge_lambda) * np.eye(k)])
            b_aug = np.concatenate([b, np.array([sum_weight]), np.zeros(k)])
            w, _ = scipy.optimize.nnls(A_aug, b_aug)
            if w.sum() > 1e-8:
                w = w / w.sum()
            M_jj[:, j_idx] = 0.0
            for idx_a, w_a in zip(nearest, w):
                M_jj[idx_a, j_idx] = float(w_a)

        return cls(
            vertex_joint_matrix=M_jv,
            joint_joint_matrix=M_jj,
            core_joints=sorted(core_set),
            surface_joints=sorted(surface_map.keys()),
            dependent_joints=sorted(dep_set),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        jv_r, jv_c = np.nonzero(np.abs(self.vertex_joint_matrix) > 1e-7)
        jj_r, jj_c = np.nonzero(np.abs(self.joint_joint_matrix) > 1e-7)
        payload = {
            "vertex_count": int(self.vertex_joint_matrix.shape[0]),
            "joint_count": int(self.vertex_joint_matrix.shape[1]),
            "jvR": jv_r.astype(int).tolist(),
            "jvC": jv_c.astype(int).tolist(),
            "jvV": self.vertex_joint_matrix[jv_r, jv_c].astype(float).tolist(),
            "jjR": jj_r.astype(int).tolist(),
            "jjC": jj_c.astype(int).tolist(),
            "jjV": self.joint_joint_matrix[jj_r, jj_c].astype(float).tolist(),
            "core_joints": self.core_joints,
            "surface_joints": self.surface_joints,
            "dependent_joints": self.dependent_joints,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "JointEstimator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        V, J = int(data["vertex_count"]), int(data["joint_count"])
        M_jv = np.zeros((V, J), dtype=np.float32)
        M_jj = np.zeros((J, J), dtype=np.float32)
        if data["jvR"]:
            M_jv[data["jvR"], data["jvC"]] = np.asarray(data["jvV"], dtype=np.float32)
        if data["jjR"]:
            M_jj[data["jjR"], data["jjC"]] = np.asarray(data["jjV"], dtype=np.float32)
        return cls(
            vertex_joint_matrix=M_jv,
            joint_joint_matrix=M_jj,
            core_joints=[int(i) for i in data["core_joints"]],
            surface_joints=[int(i) for i in data["surface_joints"]],
            dependent_joints=[int(i) for i in data["dependent_joints"]],
        )
