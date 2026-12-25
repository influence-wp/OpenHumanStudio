"""Differentiable PyTorch kinematics, LBS, Inverse-LBS, Twist-Swing, RBF, and Joint Orient helpers.

Directly models the mathematical formulations of MetaHuman CoreTechLib:
- Forward Kinematics & Linear Blend Skinning (BodyGeometry / RigGeometry)
- Inverse LBS un-skinning for unposing & residual blendshape extraction
- Shortest-Arc Joint Orientation alignment (BodyJointEstimator::FixJointOrients)
- Swing-Twist decomposition (TwistSwingLogic)
- Quaternion-driven RBF pose solvers (RBFLogic: Additive & Interpolative)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import math
import numpy as np
import torch
import torch.nn as nn

from .specs import RBFSolverSpec, SkeletonSpec, TwistSwingSpec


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


def matrix_to_euler_xyz(R: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotation matrices to XYZ Euler angles (..., 3) in radians."""
    sy = torch.clamp(-R[..., 2, 0], -1.0 + 1e-6, 1.0 - 1e-6)
    y = torch.asin(sy)
    x = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    z = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    return torch.stack([x, y, z], dim=-1)


def quaternion_to_matrix(q_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions (..., 4) in xyzw order to (..., 3, 3) rotation matrices."""
    q = q_xyzw / (torch.linalg.norm(q_xyzw, dim=-1, keepdim=True) + 1e-8)
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1)
    row1 = torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1)
    row2 = torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotation matrices to unit quaternions (..., 4) in xyzw order (differentiable)."""
    batch_shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    m00, m11, m22 = Rm[:, 0, 0], Rm[:, 1, 1], Rm[:, 2, 2]
    trace = m00 + m11 + m22

    # Four-branch Shepperd's method for numerical stability everywhere
    q = torch.zeros(Rm.shape[0], 4, dtype=R.dtype, device=R.device)

    cond0 = trace > 0
    s0 = torch.sqrt(torch.clamp(trace[cond0] + 1.0, min=1e-8)) * 2.0
    q[cond0, 3] = 0.25 * s0
    q[cond0, 0] = (Rm[cond0, 2, 1] - Rm[cond0, 1, 2]) / s0
    q[cond0, 1] = (Rm[cond0, 0, 2] - Rm[cond0, 2, 0]) / s0
    q[cond0, 2] = (Rm[cond0, 1, 0] - Rm[cond0, 0, 1]) / s0

    cond1 = (~cond0) & (m00 > m11) & (m00 > m22)
    s1 = torch.sqrt(torch.clamp(1.0 + m00[cond1] - m11[cond1] - m22[cond1], min=1e-8)) * 2.0
    q[cond1, 3] = (Rm[cond1, 2, 1] - Rm[cond1, 1, 2]) / s1
    q[cond1, 0] = 0.25 * s1
    q[cond1, 1] = (Rm[cond1, 0, 1] + Rm[cond1, 1, 0]) / s1
    q[cond1, 2] = (Rm[cond1, 0, 2] + Rm[cond1, 2, 0]) / s1

    cond2 = (~cond0) & (~cond1) & (m11 > m22)
    s2 = torch.sqrt(torch.clamp(1.0 + m11[cond2] - m00[cond2] - m22[cond2], min=1e-8)) * 2.0
    q[cond2, 3] = (Rm[cond2, 0, 2] - Rm[cond2, 2, 0]) / s2
    q[cond2, 0] = (Rm[cond2, 0, 1] + Rm[cond2, 1, 0]) / s2
    q[cond2, 1] = 0.25 * s2
    q[cond2, 2] = (Rm[cond2, 1, 2] + Rm[cond2, 2, 1]) / s2

    cond3 = (~cond0) & (~cond1) & (~cond2)
    s3 = torch.sqrt(torch.clamp(1.0 + m22[cond3] - m00[cond3] - m11[cond3], min=1e-8)) * 2.0
    q[cond3, 3] = (Rm[cond3, 1, 0] - Rm[cond3, 0, 1]) / s3
    q[cond3, 0] = (Rm[cond3, 0, 2] + Rm[cond3, 2, 0]) / s3
    q[cond3, 1] = (Rm[cond3, 1, 2] + Rm[cond3, 2, 1]) / s3
    q[cond3, 2] = 0.25 * s3

    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-8)
    # Canonical hemisphere (w >= 0) for consistent geodesic distances
    sign = torch.where(q[:, 3:4] < 0, -torch.ones_like(q[:, 3:4]), torch.ones_like(q[:, 3:4]))
    q = q * sign
    return q.reshape(*batch_shape, 4)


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


def _joint_order(parent_indices):
    J = len(parent_indices)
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
    return order


def joint_shifts(basis, rest_rotations, parents):
    """World-space FK response for translation-only columns."""
    shifts = basis.reshape(len(parents), 3, -1).copy()
    for j in _joint_order(parents):
        parent = parents[j]
        if parent >= 0:
            shifts[j] = rest_rotations[parent] @ shifts[j] + shifts[parent]
    return shifts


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

    order = _joint_order(parent_indices)

    world_list: List[Optional[torch.Tensor]] = [None] * J
    for j in order:
        p = parent_indices[j]
        if p < 0:
            world_list[j] = local_mats[..., j, :, :]
        else:
            world_list[j] = torch.matmul(world_list[p], local_mats[..., j, :, :])

    return torch.stack(world_list, dim=-3)  # (..., J, 4, 4)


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


def inverse_lbs(
    posed_vertices: torch.Tensor,
    skin_weights: torch.Tensor,
    world_matrices: torch.Tensor,
    inv_bind_matrices: torch.Tensor,
) -> torch.Tensor:
    """Inverse Linear Blend Skinning (un-skin posed vertices back to bind space).

    Mirrors BodyGeometry::EvaluateInverseSkinning for unposing scans and extracting
    residual corrective blendshapes from posed expression targets.
    """
    skin_mats = torch.matmul(world_matrices, inv_bind_matrices)
    if skin_weights.dim() == 2 and skin_mats.dim() == 4:
        blended = torch.einsum("vj,bjrc->bvrc", skin_weights, skin_mats)
    elif skin_weights.dim() == 2 and skin_mats.dim() == 3:
        blended = torch.einsum("vj,jrc->vrc", skin_weights, skin_mats)
    else:
        blended = torch.einsum("...vj,...jrc->...vrc", skin_weights, skin_mats)

    # Regularized inverse of 3x3 linear block for stability on degenerate weights
    A = blended[..., :3, :3]
    t = blended[..., :3, 3]
    rhs = (posed_vertices - t).unsqueeze(-1)
    eye = torch.eye(3, dtype=A.dtype, device=A.device) * 1e-6
    rest = torch.linalg.solve(A + eye, rhs).squeeze(-1)
    return rest


class TwistSwingLayer(nn.Module):
    """Differentiable Swing-Twist decomposition layer (mirrors MetaHuman TwistSwingLogic)."""

    def __init__(self, specs: List[TwistSwingSpec]):
        super().__init__()
        self.specs = specs

    def forward(self, local_rotations_xyz: torch.Tensor) -> torch.Tensor:
        """Apply twist-swing rules to local joint Euler rotations (..., J, 3)."""
        if not self.specs:
            return local_rotations_xyz

        out = local_rotations_xyz.clone()
        axis_map = {"x": 0, "y": 1, "z": 2}
        for spec in self.specs:
            driver_euler = local_rotations_xyz[..., spec.driver_joint, :]
            R = euler_xyz_to_matrix(driver_euler)
            q = matrix_to_quaternion(R)  # (..., 4) xyzw
            ax = axis_map[spec.twist_axis]

            # Project imaginary part onto twist axis -> twist quaternion
            q_twist = torch.zeros_like(q)
            q_twist[..., ax] = q[..., ax]
            q_twist[..., 3] = q[..., 3]
            norm_t = torch.linalg.norm(q_twist, dim=-1, keepdim=True)
            q_twist = torch.where(
                norm_t > 1e-6,
                q_twist / (norm_t + 1e-8),
                torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=q.dtype, device=q.device),
            )

            # q_swing = q * conj(q_twist)
            q_twist_conj = q_twist.clone()
            q_twist_conj[..., :3] = -q_twist_conj[..., :3]
            q_swing = _quat_mul(q, q_twist_conj)

            twist_angle = 2.0 * torch.atan2(q_twist[..., ax], torch.clamp(q_twist[..., 3], min=1e-7))
            swing_euler = matrix_to_euler_xyz(quaternion_to_matrix(q_swing))

            for idx, out_j in enumerate(spec.output_joints):
                tw = spec.twist_weights[idx] if idx < len(spec.twist_weights) else 0.0
                sw = spec.swing_weights[idx] if idx < len(spec.swing_weights) else 0.0
                delta = swing_euler * sw
                twist_vec = torch.zeros_like(delta)
                twist_vec[..., ax] = twist_angle * tw
                out[..., out_j, :] = out[..., out_j, :] + delta + twist_vec
        return out


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply xyzw quaternions."""
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def _quat_geodesic_distance(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Geodesic angular distance in [0, pi] between xyzw unit quaternions."""
    dot = torch.abs(torch.sum(q1 * q2, dim=-1))
    dot = torch.clamp(dot, 0.0, 1.0 - 1e-6)
    return 2.0 * torch.acos(dot)


def _rbf_kernel(dist: torch.Tensor, radius: float, kernel: str) -> torch.Tensor:
    r = max(float(radius), 1e-5)
    u = dist / r
    if kernel == "gaussian":
        return torch.exp(-(u * u))
    if kernel == "linear":
        return torch.clamp(1.0 - u, min=0.0)
    if kernel == "cubic":
        return torch.clamp(1.0 - u, min=0.0) ** 3
    if kernel == "quintic":
        t = torch.clamp(1.0 - u, min=0.0)
        return t ** 5
    raise ValueError(f"Unknown RBF kernel: {kernel}")


class RBFLogicLayer(nn.Module):
    """Differentiable quaternion-driven RBF Pose Solver (mirrors MetaHuman RBFLogic).

    Supports both Additive and Interpolative (normalized / solved-weight) RBF solvers.
    """

    def __init__(self, specs: List[RBFSolverSpec]):
        super().__init__()
        self.specs = specs
        self.num_pose_controls = (
            max((max(s.pose_control_indices, default=-1) for s in specs), default=-1) + 1
            if specs
            else 0
        )
        # Precompute target quaternions & interpolative inverse Gram matrices as buffers
        for i, spec in enumerate(specs):
            tq = torch.tensor(spec.target_quaternions, dtype=torch.float32)  # (P, D, 4)
            tq = tq / (torch.linalg.norm(tq, dim=-1, keepdim=True) + 1e-8)
            self.register_buffer(f"targets_{i}", tq)

            P = tq.shape[0]
            # Pairwise distance matrix across all driver joints (RMS geodesic)
            diff_d = torch.zeros(P, P, dtype=torch.float32)
            for p1 in range(P):
                for p2 in range(P):
                    d_vec = _quat_geodesic_distance(tq[p1], tq[p2])
                    diff_d[p1, p2] = torch.sqrt(torch.mean(d_vec * d_vec) + 1e-12)

            radius = spec.radius
            if spec.automatic_radius and P > 1:
                nonzero = diff_d[diff_d > 1e-4]
                if nonzero.numel() > 0:
                    radius = float(torch.mean(nonzero).item())
            self.register_buffer(f"radius_{i}", torch.tensor(radius, dtype=torch.float32))

            K = _rbf_kernel(diff_d, radius, spec.kernel)
            K_inv = torch.linalg.inv(K + torch.eye(P) * 1e-4)
            self.register_buffer(f"K_inv_{i}", K_inv)

    def forward(self, delta_local_rotations_xyz: torch.Tensor) -> torch.Tensor:
        """Compute RBF pose control activations (..., num_rbf_controls) from joint delta rotations (..., J, 3)."""
        batch_shape = delta_local_rotations_xyz.shape[:-2]
        out = torch.zeros(
            *batch_shape,
            self.num_pose_controls,
            dtype=delta_local_rotations_xyz.dtype,
            device=delta_local_rotations_xyz.device,
        )
        if not self.specs:
            return out

        for i, spec in enumerate(self.specs):
            driver_eulers = delta_local_rotations_xyz[..., spec.driver_joint_indices, :]  # (..., D, 3)
            driver_q = matrix_to_quaternion(euler_xyz_to_matrix(driver_eulers))  # (..., D, 4)
            targets = getattr(self, f"targets_{i}").to(driver_q.dtype)  # (P, D, 4)
            radius = float(getattr(self, f"radius_{i}").item())

            # Distance from current driver_q (..., 1, D, 4) to targets (P, D, 4)
            d_vec = _quat_geodesic_distance(driver_q.unsqueeze(-3), targets)  # (..., P, D)
            dist = torch.sqrt(torch.mean(d_vec * d_vec, dim=-1) + 1e-12)  # (..., P)
            phi = _rbf_kernel(dist, radius, spec.kernel)  # (..., P)

            if spec.solver_type == "interpolative":
                K_inv = getattr(self, f"K_inv_{i}").to(phi.dtype)
                weights = torch.matmul(phi, K_inv.T)
                weights = torch.clamp(weights, min=0.0, max=1.0)
            else:
                weights = torch.clamp(phi, min=0.0, max=1.0)

            for p_idx, ctrl_idx in enumerate(spec.pose_control_indices):
                out[..., ctrl_idx] = out[..., ctrl_idx] + weights[..., p_idx]

        return out


def fix_joint_orients(
    skeleton: SkeletonSpec,
    target_world_positions: np.ndarray,
    target_vertices: np.ndarray,
    archetype_vertices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recompute anatomically consistent joint orientations via Shortest-Arc X-aiming.

    Directly mirrors MetaHuman's BodyJointEstimator::FixJointOrients:
    - Aligns each core joint's local X axis along the bone toward its primary child (or aim vertex)
      using shortest-arc swing while preserving twist around X from the archetype bind frame.
    - Dependent joints inherit parent orientation.
    - Returns (new_local_translations (J, 3), new_local_rotations_xyz (J, 3) radians).
    """
    J = skeleton.num_joints
    arch_t = torch.tensor(skeleton.rest_local_translations, dtype=torch.float32)
    arch_r = torch.tensor(skeleton.rest_local_rotations_xyz, dtype=torch.float32)
    arch_bind = forward_kinematics(arch_t, arch_r, skeleton.parent_indices).numpy()  # (J, 4, 4)

    world_rots = [arch_bind[j, :3, :3].copy() for j in range(J)]
    core_set = set(skeleton.core_joint_indices) if skeleton.core_joint_indices else set(range(J))

    def aim_shortest_arc(R0: np.ndarray, origin: np.ndarray, target_pos: np.ndarray, aim_opposite: bool) -> np.ndarray:
        x0, y0, z0 = R0[:, 0], R0[:, 1], R0[:, 2]
        b = target_pos - origin
        n = float(np.linalg.norm(b))
        if n < 1e-6:
            return R0
        b = (-b if aim_opposite else b) / n
        dot = float(np.clip(np.dot(x0, b), -1.0, 1.0))
        if dot > 1.0 - 1e-6:
            R1 = R0.copy()
        elif dot < -1.0 + 1e-6:
            # 180 deg flip around orthogonal axis
            ortho = np.cross(x0, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            if np.linalg.norm(ortho) < 1e-4:
                ortho = np.cross(x0, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            ortho /= np.linalg.norm(ortho)
            K = np.array([[0, -ortho[2], ortho[1]], [ortho[2], 0, -ortho[0]], [-ortho[1], ortho[0], 0]], dtype=np.float32)
            R_swing = np.eye(3, dtype=np.float32) + 2.0 * (K @ K)
            R1 = R_swing @ R0
        else:
            axis = np.cross(x0, b)
            s = float(np.linalg.norm(axis))
            axis /= s
            angle = math.acos(dot)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float32)
            R_swing = np.eye(3, dtype=np.float32) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
            R1 = R_swing @ R0

        # Preserve twist around new X axis
        x1, y1, z1 = R1[:, 0], R1[:, 1], R1[:, 2]
        u = y0 - x1 * float(np.dot(x1, y0))
        if np.linalg.norm(u) < 1e-6:
            u = z0 - x1 * float(np.dot(x1, z0))
        if np.linalg.norm(u) < 1e-6:
            return R1
        u /= np.linalg.norm(u)
        theta = math.atan2(float(np.dot(z1, u)), float(np.dot(y1, u)))
        K1 = np.array([[0, -x1[2], x1[1]], [x1[2], 0, -x1[0]], [-x1[1], x1[0], 0]], dtype=np.float32)
        R_twist = np.eye(3, dtype=np.float32) + math.sin(theta) * K1 + (1.0 - math.cos(theta)) * (K1 @ K1)
        return (R_twist @ R1).astype(np.float32)

    for j in range(1, J):
        if j not in core_set:
            continue
        name = skeleton.joint_names[j]
        p_arch = arch_bind[j, :3, 3]
        aim_axis = arch_bind[j, :3, 0]
        aim_axis /= np.linalg.norm(aim_axis) + 1e-8

        target_pos = None
        arch_target = None
        if name in skeleton.aim_vertex_targets:
            v_id = skeleton.aim_vertex_targets[name]
            target_pos = target_vertices[v_id]
            arch_target = archetype_vertices[v_id]
        elif name in skeleton.aim_joint_targets:
            idxs = [skeleton.joint_index(c) for c in skeleton.aim_joint_targets[name]]
            target_pos = np.mean(target_world_positions[idxs], axis=0)
            arch_target = np.mean(arch_bind[idxs, :3, 3], axis=0)

        best_signed = 1.0
        if target_pos is not None and arch_target is not None:
            d = arch_target - p_arch
            dn = float(np.linalg.norm(d))
            if dn > 1e-6:
                best_signed = float(np.dot(aim_axis, d / dn))
            else:
                target_pos = None

        if target_pos is None:
            best_score = -1.0
            for c in range(J):
                if skeleton.parent_indices[c] != j or c not in core_set:
                    continue
                d = arch_bind[c, :3, 3] - p_arch
                dn = float(np.linalg.norm(d))
                if dn < 1e-6:
                    continue
                signed = float(np.dot(aim_axis, d / dn))
                score = abs(signed)
                if score > best_score and score > 0.7:
                    best_score = score
                    best_signed = signed
                    target_pos = target_world_positions[c]

        if target_pos is not None:
            world_rots[j] = aim_shortest_arc(world_rots[j], target_world_positions[j], target_pos, best_signed < 0.0)

    core_parent_set = {skeleton.parent_indices[c] for c in core_set if skeleton.parent_indices[c] >= 0}
    inherit_set = set(skeleton.dependent_joint_indices) | {
        idx for idx, jn in enumerate(skeleton.joint_names)
        if skeleton.is_bd_corrective(idx) or "_helper" in jn.lower() or "_corr" in jn.lower()
    }
    for j in inherit_set:
        # Never overwrite structural chain parents (e.g. clavicle_l/r) whose children are core limb bones!
        if j in core_parent_set:
            continue
        p = skeleton.parent_indices[j]
        if p >= 0:
            world_rots[j] = world_rots[p].copy()

    # Convert world transforms back to parent-local translations & XYZ Euler rotations
    local_t = np.zeros((J, 3), dtype=np.float32)
    local_r = np.zeros((J, 3), dtype=np.float32)
    for j in range(J):
        p = skeleton.parent_indices[j]
        if p < 0:
            local_t[j] = target_world_positions[j]
            R_loc = world_rots[j]
        else:
            R_p = world_rots[p]
            local_t[j] = R_p.T @ (target_world_positions[j] - target_world_positions[p])
            R_loc = R_p.T @ world_rots[j]
        euler = matrix_to_euler_xyz(torch.tensor(R_loc, dtype=torch.float32)).numpy()
        local_r[j] = euler

    return local_t, local_r


def orient_skeleton_metahuman(
    joint_names: Sequence[str],
    parent_indices: Sequence[int],
    world_positions: np.ndarray,
    up_axis: str = "Y",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orient a humanoid skeleton with strict uniform +X Parent->Child bone-aim convention.

    Every structural bone across spine, left/right arms, and left/right legs satisfies:
      - Primary bone aim axis = local +X strictly pointing from parent toward primary child (`dot(+X, child - parent) == +1.0000`)!
      - Secondary reference axis = local +Y pointing consistently posterior (-Z_world, orthogonalized against +X),
        with +Z = +X × +Y guaranteeing right-handed orthonormal frames (`det(R) == +1.0000`).
      - Both left & right legs point +X DOWNWARD identically; both left & right arms point +X OUTWARD identically;
        spine/neck/head point +X UPWARD identically.
      - Twist procedural children (`*_twist*`) & `bd_*` aux bones inherit exact parent world frame so `rx` = pure bone twist!

    Returns:
        rest_local_translations: (J, 3) float32 in parent oriented local frame (`R_parent^T @ (J_j - J_p)`)
        rest_local_rotations_xyz: (J, 3) float32 XYZ Euler radians (`R_local = R_parent^T @ R_world`)
        world_rotations: (J, 3, 3) float32 orthonormal right-handed (`det = +1`) world frames per joint
    """
    J = len(joint_names)
    pos = np.asarray(world_positions, dtype=np.float64)
    parents = list(parent_indices)

    # Topological evaluation order (parent always before child)
    order: List[int] = []
    visited = [False] * J

    def _visit(idx: int) -> None:
        if visited[idx]:
            return
        p = parents[idx]
        if p >= 0 and not visited[p]:
            _visit(p)
        visited[idx] = True
        order.append(idx)

    for j in range(J):
        _visit(j)

    children_map: List[List[int]] = [[] for _ in range(J)]
    for j, p in enumerate(parents):
        if 0 <= p < J:
            children_map[p].append(j)

    def _is_aux_or_twist(jn: str) -> bool:
        jl = jn.lower()
        return (
            jl.startswith("bd_")
            or "twist" in jl
            or "_helper" in jl
            or "_corr" in jl
            or "_proc" in jl
            or "null" in jl
        )

    def _pick_primary_child(j: int) -> Optional[int]:
        jn_l = joint_names[j].lower()
        cands = [c for c in children_map[j] if not _is_aux_or_twist(joint_names[c])]
        if not cands:
            # Traverse through intermediate procedural twist chains (e.g. MHR l_lowarm -> l_lowarm_twist* -> l_wrist)
            queue = [c for c in children_map[j] if "twist" in joint_names[c].lower()]
            seen_q = set(queue)
            while queue:
                cur = queue.pop(0)
                for ch in children_map[cur]:
                    if not _is_aux_or_twist(joint_names[ch]):
                        cands.append(ch)
                    elif "twist" in joint_names[ch].lower() and ch not in seen_q:
                        seen_q.add(ch)
                        queue.append(ch)
        if not cands:
            # Explicit anatomical distal fallback for MHR where `l_wrist` is sibling under `l_lowarm_twist*` or parented via twist
            j_lookup = {n.lower(): idx for idx, n in enumerate(joint_names)}
            direct_aim = {
                "l_lowarm": "l_wrist", "r_lowarm": "r_wrist",
                "l_uparm": "l_lowarm", "r_uparm": "r_lowarm",
                "l_upleg": "l_lowleg", "r_upleg": "r_lowleg",
                "l_lowleg": "l_foot", "r_lowleg": "r_foot",
                "c_neck": "c_head",
            }
            if jn_l in direct_aim and direct_aim[jn_l] in j_lookup:
                return j_lookup[direct_aim[jn_l]]
            return None
        # Explicit anatomical chain preference so pelvis aims up to spine1 (not upleg) and spine3 aims up to neck (not clavicle)
        prefs = []
        if "pelvis" in jn_l or jn_l == "root":
            prefs = ["spine1", "spine_01", "spine"]
        elif "spine3" in jn_l or "spine_05" in jn_l or "spine_04" in jn_l:
            prefs = ["neck", "spine"]
        elif "neck" in jn_l:
            prefs = ["head", "neck"]
        elif "clavicle" in jn_l:
            prefs = ["uparm", "upperarm"]
        elif "uparm" in jn_l or "upperarm" in jn_l:
            prefs = ["lowarm", "lowerarm"]
        elif "lowarm" in jn_l or "lowerarm" in jn_l:
            prefs = ["wrist", "hand"]
        elif "wrist" in jn_l or "hand" in jn_l:
            prefs = ["middle", "index", "hand"]
        elif "upleg" in jn_l or "thigh" in jn_l:
            prefs = ["lowleg", "calf"]
        elif "lowleg" in jn_l or "calf" in jn_l:
            prefs = ["foot"]
        elif "foot" in jn_l:
            prefs = ["ball", "toe"]
        for kw in prefs:
            for c in cands:
                if kw in joint_names[c].lower():
                    return c
        # Default: longest child bone vector
        return max(cands, key=lambda c: float(np.linalg.norm(pos[c] - pos[j])))

    def _build_frame(x_dir: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
        x = x_dir / max(float(np.linalg.norm(x_dir)), 1e-8)
        y = y_hint - float(np.dot(y_hint, x)) * x
        if float(np.linalg.norm(y)) < 1e-5:
            alt = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(x[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            y = alt - float(np.dot(alt, x)) * x
        y /= max(float(np.linalg.norm(y)), 1e-8)
        z = np.cross(x, y)
        z /= max(float(np.linalg.norm(z)), 1e-8)
        y = np.cross(z, x)
        return np.stack([x, y, z], axis=1)  # columns = [locX, locY, locZ], det == +1.0

    # World axes (Y-up: +Y up, +Z front, +X char-left; Z-up: +Z up, +Y front, +X char-left)
    back_w = np.array([0.0, 0.0, -1.0], dtype=np.float64) if up_axis.upper() == "Y" else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    front_w = -back_w

    world_rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], J, axis=0)
    for j in order:
        p = parents[j]
        jn = joint_names[j]
        jl = jn.lower()
        if p < 0 or jl in ("root", "body_world"):
            world_rots[j] = np.eye(3, dtype=np.float64)
            continue
        if _is_aux_or_twist(jn):
            # Twist procedural children and `bd_*` aux bones inherit exact parent bone orientation!
            world_rots[j] = world_rots[p].copy()
            continue

        c = _pick_primary_child(j)
        if c is None or float(np.linalg.norm(pos[c] - pos[j])) < 1e-5:
            world_rots[j] = world_rots[p].copy()
            continue

        bone_dir = pos[c] - pos[j]
        bone_dir /= float(np.linalg.norm(bone_dir))

        # Strict uniform Parent -> Child +X convention across ALL midline, left, and right chains!
        # (+X ALWAYS points from parent to child; +Y points consistently posterior -Z_world; +Z = +X × +Y, det == +1.0)
        world_rots[j] = _build_frame(bone_dir, back_w)

    local_t = np.zeros((J, 3), dtype=np.float32)
    local_r = np.zeros((J, 3), dtype=np.float32)
    for j in range(J):
        p = parents[j]
        if p < 0:
            local_t[j] = pos[j].astype(np.float32)
            R_loc = world_rots[j]
        else:
            R_p = world_rots[p]
            local_t[j] = (R_p.T @ (pos[j] - pos[p])).astype(np.float32)
            R_loc = R_p.T @ world_rots[j]
        local_r[j] = matrix_to_euler_xyz(torch.tensor(R_loc, dtype=torch.float32)).numpy()

    return local_t, local_r, world_rots.astype(np.float32)
