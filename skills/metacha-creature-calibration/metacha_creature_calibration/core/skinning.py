"""Rest transforms and linear blend skinning for binding tests."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import math
import numpy as np
import torch


def euler_xyz_to_matrix(euler_xyz: torch.Tensor) -> torch.Tensor:
    """Convert Euler angles (rx, ry, rz) in radians to (..., 3, 3) rotation matrices (column-vector convention).

    Exact convention: R = Rz(rz) @ Ry(ry) @ Rx(rx) — Extrinsic XYZ (equivalently Intrinsic Z-Y'-X''),
    matching Maya default RotateOrder=XYZ and MetaHuman RigLogic / Eigen EulerXYZ.
    """
    cx = torch.cos(euler_xyz[..., 0])
    sx = torch.sin(euler_xyz[..., 0])
    cy = torch.cos(euler_xyz[..., 1])
    sy = torch.sin(euler_xyz[..., 1])
    cz = torch.cos(euler_xyz[..., 2])
    sz = torch.sin(euler_xyz[..., 2])

    r00 = cy * cz
    r01 = sx * sy * cz - cx * sz
    r02 = cx * sy * cz + sx * sz
    r10 = cy * sz
    r11 = sx * sy * sz + cx * cz
    r12 = cx * sy * sz - sx * cz
    r20 = -sy
    r21 = sx * cy
    r22 = cx * cy

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def compose_affine(
    translations: torch.Tensor,
    rotations_mat: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build (..., 4, 4) affine matrices from translation (..., 3), rotation (..., 3, 3), optional scale (..., 3)."""
    linear = rotations_mat
    if scales is not None:
        linear = linear * scales.unsqueeze(-2)
    shape = translations.shape[:-1]
    T = torch.zeros(*shape, 4, 4, dtype=translations.dtype, device=translations.device)
    T[..., :3, :3] = linear
    T[..., :3, 3] = translations
    T[..., 3, 3] = 1.0
    return T


def forward_kinematics(
    local_translations: torch.Tensor,
    local_rotations_xyz: torch.Tensor,
    parent_indices: Sequence[int],
    local_scales: Optional[torch.Tensor] = None,
    pose_rotations_xyz: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute world transform matrices (..., J, 4, 4) via hierarchical forward kinematics.

    Supports arbitrary parent order (topologically sorted internally).
    When `pose_rotations_xyz` is supplied, composes exact Joint-Orient matrix multiplication
    matching UE 5.9 MetaHuman / Maya: `R_local = R(local_rotations_xyz) @ R(pose_rotations_xyz)`,
    so `pose_rotations_xyz` acts strictly in each joint's oriented bone-local X/Y/Z frame
    (X = bone twist axis, Y = swing, Z = primary flexion) with zero Euler gimbal mixing!
    """
    J = len(parent_indices)
    R = euler_xyz_to_matrix(local_rotations_xyz)
    if pose_rotations_xyz is not None:
        R = torch.matmul(R, euler_xyz_to_matrix(pose_rotations_xyz))
    local_mats = compose_affine(local_translations, R, local_scales)

    # Topological ordering so child always evaluates after parent
    order: List[int] = []
    visited = [False] * J

    def visit(idx: int) -> None:
        if visited[idx]:
            return
        p = parent_indices[idx]
        if p >= 0 and not visited[p]:
            visit(p)
        visited[idx] = True
        order.append(idx)

    for j in range(J):
        visit(j)

    world_list: List[Optional[torch.Tensor]] = [None] * J
    for j in order:
        p = parent_indices[j]
        if p < 0:
            world_list[j] = local_mats[..., j, :, :]
        else:
            world_list[j] = torch.matmul(world_list[p], local_mats[..., j, :, :])

    return torch.stack(world_list, dim=-3)


def compute_bind_matrices(
    rest_local_translations: torch.Tensor,
    rest_local_rotations_xyz: torch.Tensor,
    parent_indices: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (bind_world_matrices, inverse_bind_matrices), each (..., J, 4, 4)."""
    bind = forward_kinematics(rest_local_translations, rest_local_rotations_xyz, parent_indices)
    inv_bind = torch.linalg.inv(bind)
    return bind, inv_bind


def lbs(
    rest_vertices: torch.Tensor,
    skin_weights: torch.Tensor,
    world_matrices: torch.Tensor,
    inv_bind_matrices: torch.Tensor,
) -> torch.Tensor:
    """Differentiable Linear Blend Skinning.

    Args:
        rest_vertices: (..., V, 3)
        skin_weights: (V, J) or (..., V, J)
        world_matrices: (..., J, 4, 4)
        inv_bind_matrices: (..., J, 4, 4)
    Returns:
        deformed_vertices: (..., V, 3)
    """
    skin_mats = torch.matmul(world_matrices, inv_bind_matrices)  # (..., J, 4, 4)
    if skin_weights.dim() == 2 and skin_mats.dim() == 4:
        # Batch broadcast: (V, J) x (B, J, 4, 4) -> (B, V, 4, 4)
        blended = torch.einsum("vj,bjrc->bvrc", skin_weights, skin_mats)
    elif skin_weights.dim() == 2 and skin_mats.dim() == 3:
        blended = torch.einsum("vj,jrc->vrc", skin_weights, skin_mats)
    else:
        blended = torch.einsum("...vj,...jrc->...vrc", skin_weights, skin_mats)

    ones = torch.ones_like(rest_vertices[..., :1])
    v_h = torch.cat([rest_vertices, ones], dim=-1)  # (..., V, 4)
    v_out = torch.einsum("...vrc,...vc->...vr", blended, v_h)
    return v_out[..., :3]
