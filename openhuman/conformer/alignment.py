"""Shared geometry alignment, ICP correspondence search, and Laplacian regularization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.spatial
import torch


@dataclass
class ConformReport:
    initial_rmse_mm: float
    parametric_rmse_mm: float
    final_rmse_mm: float
    estimated_scale: float
    estimated_translation: np.ndarray


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted per-vertex unit normals (V, 3)."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(norms, 1e-8)).astype(np.float32)


def build_edge_pairs(faces: np.ndarray) -> np.ndarray:
    """Extract unique undirected edges (E, 2) from triangle faces (F, 3) for fast Laplacian loss."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges = np.sort(edges, axis=1)
    return np.unique(edges, axis=0).astype(np.int64)


def laplacian_smoothness_loss(deltas: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """First-order membrane / edge-difference smoothness over displacement field deltas (V, 3)."""
    diff = deltas[edges[:, 0]] - deltas[edges[:, 1]]
    return torch.mean(diff * diff)


def coarse_align_to_target(
    source_vertices: np.ndarray,
    target_vertices: np.ndarray,
    source_landmarks: Optional[Dict[str, int]] = None,
    target_landmarks: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[float, np.ndarray]:
    """Estimate coarse uniform scale & translation aligning source to target (canonical orientation).

    Uses matched 3D landmarks if provided, otherwise falls back to bounding-box height & centroid.
    """
    if source_landmarks and target_landmarks:
        common = [k for k in source_landmarks if k in target_landmarks]
        if len(common) >= 3:
            src_pts = np.stack([source_vertices[source_landmarks[k]] for k in common], axis=0)
            tgt_pts = np.stack([np.asarray(target_landmarks[k], dtype=np.float32) for k in common], axis=0)
            src_c = src_pts.mean(axis=0)
            tgt_c = tgt_pts.mean(axis=0)
            s_rad = float(np.sqrt(np.mean(np.sum((src_pts - src_c) ** 2, axis=1))) + 1e-8)
            t_rad = float(np.sqrt(np.mean(np.sum((tgt_pts - tgt_c) ** 2, axis=1))) + 1e-8)
            scale = float(np.clip(t_rad / s_rad, 0.5, 2.0))
            trans = (tgt_c - scale * src_c).astype(np.float32)
            return scale, trans

    # Bounding-box alignment
    src_min, src_max = source_vertices.min(axis=0), source_vertices.max(axis=0)
    tgt_min, tgt_max = target_vertices.min(axis=0), target_vertices.max(axis=0)
    src_ext = float(np.linalg.norm(src_max - src_min) + 1e-8)
    tgt_ext = float(np.linalg.norm(tgt_max - tgt_min) + 1e-8)
    scale = float(np.clip(tgt_ext / src_ext, 0.5, 2.0))
    src_c = 0.5 * (src_min + src_max)
    tgt_c = 0.5 * (tgt_min + tgt_max)
    trans = (tgt_c - scale * src_c).astype(np.float32)
    return scale, trans


def find_icp_correspondences(
    source_verts: np.ndarray,
    target_tree: scipy.spatial.cKDTree,
    target_verts: np.ndarray,
    source_normals: Optional[np.ndarray] = None,
    target_normals: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
    min_normal_dot: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find closest target vertices & validity weights (mirrors MetaHuman ICPConstraints)."""
    dists, idx = target_tree.query(source_verts, workers=-1)
    matched_pts = target_verts[idx]
    weights = np.ones(len(source_verts), dtype=np.float32)

    if max_distance is not None:
        weights *= (dists <= max_distance).astype(np.float32)

    if source_normals is not None and target_normals is not None:
        dots = np.sum(source_normals * target_normals[idx], axis=1)
        weights *= (dots >= min_normal_dot).astype(np.float32)

    return matched_pts.astype(np.float32), idx.astype(np.int64), weights
