"""Zero-download anatomically structured synthetic Body + Face + Expression + ROM dataset generator.

Used for:
1. Instant offline smoke-testing & CI verification of every training/conforming/rigging stage.
2. Reference blueprint showing how custom ArchetypeSpec (mesh, skeleton, regions, measurements,
   landmarks, accessories, RigSchema) is structured for ANY custom topology.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import math
import numpy as np
import torch

from ..core.skinning import (
    compute_bind_matrices,
    euler_xyz_to_matrix,
    forward_kinematics,
    lbs,
    matrix_to_quaternion,
    RBFLogicLayer,
    TwistSwingLayer,
)
from ..core.specs import (
    AnimatedMapRule,
    ArchetypeSpec,
    GuiToRawRule,
    MeasurementContourSpec,
    PatchSpec,
    PSDRule,
    RBFSolverSpec,
    RigSchema,
    SkeletonSpec,
    TwistSwingSpec,
)
from .base import BodyDataset, BodySample, FaceDataset, FaceSample


def _make_tube(
    centers: np.ndarray,  # (R, 3)
    radii_x: np.ndarray,  # (R,)
    radii_z: np.ndarray,  # (R,)
    n_seg: int = 16,
    cap_bottom: bool = False,
    cap_top: bool = False,
    axis: str = "y",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a clean closed-ring triangulated limb/torso tube."""
    R = len(centers)
    angles = np.linspace(0, 2 * math.pi, n_seg, endpoint=False, dtype=np.float32)
    verts = []
    for r in range(R):
        cx, cy, cz = centers[r]
        rx, rz = radii_x[r], radii_z[r]
        for a in angles:
            if axis == "y":
                verts.append([cx + rx * math.cos(a), cy, cz + rz * math.sin(a)])
            else:
                # Arm extending along X: ellipse in Y-Z plane
                verts.append([cx, cy + rx * math.cos(a), cz + rz * math.sin(a)])
    verts_arr = np.asarray(verts, dtype=np.float32)

    faces = []
    for r in range(R - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            v00 = r * n_seg + s
            v01 = r * n_seg + s_next
            v10 = (r + 1) * n_seg + s
            v11 = (r + 1) * n_seg + s_next
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    if cap_bottom:
        c_idx = len(verts_arr)
        verts_arr = np.vstack([verts_arr, centers[0:1]])
        for s in range(n_seg):
            faces.append([c_idx, (s + 1) % n_seg, s])
    if cap_top:
        c_idx = len(verts_arr)
        verts_arr = np.vstack([verts_arr, centers[-1:]])
        base = (R - 1) * n_seg
        for s in range(n_seg):
            faces.append([c_idx, base + s, base + (s + 1) % n_seg])

    return verts_arr.astype(np.float32), np.asarray(faces, dtype=np.int32)


def _make_sphere(center: np.ndarray, radii: Tuple[float, float, float], n_lat: int = 12, n_lon: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    rx, ry, rz = radii
    verts = []
    for i in range(n_lat + 1):
        phi = math.pi * i / n_lat
        y = center[1] + ry * math.cos(phi)
        r_ring = math.sin(phi)
        for j in range(n_lon):
            theta = 2 * math.pi * j / n_lon
            x = center[0] + rx * r_ring * math.cos(theta)
            z = center[2] + rz * r_ring * math.sin(theta)
            verts.append([x, y, z])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            faces.append([a, c, d])
            faces.append([a, d, b])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _merge_meshes(parts: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    all_v = []
    all_f = []
    ranges = []
    offset = 0
    for v, f in parts:
        all_v.append(v)
        all_f.append(f + offset)
        ranges.append((offset, offset + len(v)))
        offset += len(v)
    return np.vstack(all_v).astype(np.float32), np.vstack(all_f).astype(np.int32), ranges


def _compute_smooth_skin_weights(vertices: np.ndarray, world_joints: np.ndarray, parent_indices: List[int], k: int = 4) -> np.ndarray:
    """Compute smooth distance-to-bone-segment skinning weights (V, J)."""
    V = vertices.shape[0]
    J = world_joints.shape[0]
    dists = np.full((V, J), 1e6, dtype=np.float32)

    for j in range(J):
        p = parent_indices[j]
        if p < 0:
            dists[:, j] = np.linalg.norm(vertices - world_joints[j], axis=1)
        else:
            a = world_joints[p]
            b = world_joints[j]
            ab = b - a
            ab_len2 = float(np.dot(ab, ab))
            if ab_len2 < 1e-8:
                dists[:, j] = np.linalg.norm(vertices - b, axis=1)
            else:
                t = np.clip(((vertices - a) @ ab) / ab_len2, 0.0, 1.0)
                proj = a[None, :] + t[:, None] * ab[None, :]
                dists[:, j] = np.linalg.norm(vertices - proj, axis=1)

    # Gaussian falloff over top-k nearest bones
    W = np.zeros((V, J), dtype=np.float32)
    sigma = 0.14
    for v in range(V):
        idx = np.argsort(dists[v])[:k]
        d = dists[v, idx]
        w = np.exp(-((d / sigma) ** 2))
        W[v, idx] = w / (w.sum() + 1e-8)
    return W


def build_synthetic_body_archetype() -> ArchetypeSpec:
    """Build a complete custom humanoid body ArchetypeSpec (1.72m Y-up, 19 joints, regions, RBF, TwistSwing)."""
    n_seg = 16
    # Torso + Neck + Head (Y from 0.85 to 1.72)
    torso_y = np.array([0.85, 0.92, 1.02, 1.15, 1.28, 1.38, 1.44, 1.49, 1.56, 1.65, 1.72], dtype=np.float32)
    torso_rx = np.array([0.16, 0.175, 0.145, 0.155, 0.18, 0.19, 0.07, 0.06, 0.085, 0.095, 0.05], dtype=np.float32)
    torso_rz = np.array([0.11, 0.125, 0.105, 0.115, 0.125, 0.115, 0.065, 0.06, 0.095, 0.105, 0.055], dtype=np.float32)
    torso_c = np.stack([np.zeros_like(torso_y), torso_y, np.zeros_like(torso_y)], axis=1)
    torso_v, torso_f = _make_tube(torso_c, torso_rx, torso_rz, n_seg=n_seg, cap_bottom=True, cap_top=True, axis="y")

    # Left Arm (A-pose angled down 30 deg)
    arm_t = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    arm_x_l = 0.18 + arm_t * 0.56
    arm_y_l = 1.38 - arm_t * 0.34
    arm_r = np.array([0.065, 0.055, 0.048, 0.045, 0.04, 0.033, 0.042], dtype=np.float32)
    arm_l_v, arm_l_f = _make_tube(
        np.stack([arm_x_l, arm_y_l, np.zeros_like(arm_x_l)], axis=1), arm_r, arm_r * 0.9, n_seg=10, cap_top=True, axis="x"
    )
    arm_r_v, arm_r_f = _make_tube(
        np.stack([-arm_x_l, arm_y_l, np.zeros_like(arm_x_l)], axis=1), arm_r, arm_r * 0.9, n_seg=10, cap_top=True, axis="x"
    )

    # Left & Right Legs (Y from 0.88 down to 0.0)
    leg_y = np.linspace(0.88, 0.0, 9, dtype=np.float32)
    leg_rx = np.array([0.095, 0.088, 0.075, 0.064, 0.058, 0.062, 0.05, 0.042, 0.055], dtype=np.float32)
    leg_rz = np.array([0.095, 0.09, 0.078, 0.068, 0.062, 0.065, 0.052, 0.05, 0.09], dtype=np.float32)
    leg_l_c = np.stack([np.full_like(leg_y, 0.095), leg_y, np.zeros_like(leg_y)], axis=1)
    leg_r_c = np.stack([np.full_like(leg_y, -0.095), leg_y, np.zeros_like(leg_y)], axis=1)
    leg_l_v, leg_l_f = _make_tube(leg_l_c, leg_rx, leg_rz, n_seg=12, cap_top=True, cap_bottom=True, axis="y")
    leg_r_v, leg_r_f = _make_tube(leg_r_c, leg_rx, leg_rz, n_seg=12, cap_top=True, cap_bottom=True, axis="y")

    verts, faces, ranges = _merge_meshes(
        [(torso_v, torso_f), (arm_l_v, arm_l_f), (arm_r_v, arm_r_f), (leg_l_v, leg_l_f), (leg_r_v, leg_r_f)]
    )

    # 19-joint custom skeleton (including 2 twist helper joints & 2 corrective shoulder helper joints!)
    joint_names = [
        "pelvis",           # 0
        "spine_01",         # 1
        "spine_02",         # 2
        "neck",             # 3
        "head",             # 4
        "upperarm_l",       # 5
        "lowerarm_l",       # 6
        "hand_l",           # 7
        "upperarm_r",       # 8
        "lowerarm_r",       # 9
        "hand_r",           # 10
        "thigh_l",          # 11
        "calf_l",           # 12
        "foot_l",           # 13
        "thigh_r",          # 14
        "calf_r",           # 15
        "foot_r",           # 16
        "lowerarm_twist_l", # 17 (twist helper)
        "deltoid_corr_l",   # 18 (RBF corrective surface/helper joint)
    ]
    parent_indices = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15, 6, 5]
    world_j = np.array(
        [
            [0.0, 0.92, 0.0],       # pelvis
            [0.0, 1.10, 0.0],       # spine_01
            [0.0, 1.32, 0.0],       # spine_02
            [0.0, 1.46, 0.0],       # neck
            [0.0, 1.60, 0.0],       # head
            [0.18, 1.38, 0.0],      # upperarm_l
            [0.44, 1.22, 0.0],      # lowerarm_l
            [0.70, 1.06, 0.0],      # hand_l
            [-0.18, 1.38, 0.0],     # upperarm_r
            [-0.44, 1.22, 0.0],     # lowerarm_r
            [-0.70, 1.06, 0.0],     # hand_r
            [0.095, 0.86, 0.0],     # thigh_l
            [0.095, 0.45, 0.0],     # calf_l
            [0.095, 0.05, 0.0],     # foot_l
            [-0.095, 0.86, 0.0],    # thigh_r
            [-0.095, 0.45, 0.0],    # calf_r
            [-0.095, 0.05, 0.0],    # foot_r
            [0.57, 1.14, 0.0],      # lowerarm_twist_l
            [0.20, 1.42, 0.02],     # deltoid_corr_l
        ],
        dtype=np.float32,
    )
    local_t = np.zeros_like(world_j)
    for j, p in enumerate(parent_indices):
        local_t[j] = world_j[j] if p < 0 else (world_j[j] - world_j[p])
    local_r = np.zeros_like(world_j)

    # Find nearest surface vertex for deltoid_corr_l
    deltoid_vid = int(np.argmin(np.linalg.norm(verts - world_j[18], axis=1)))
    world_j[18] = verts[deltoid_vid]
    local_t[18] = world_j[18] - world_j[5]

    skeleton = SkeletonSpec(
        joint_names=joint_names,
        parent_indices=parent_indices,
        rest_local_translations=local_t,
        rest_local_rotations_xyz=local_r,
        core_joint_indices=list(range(17)),
        surface_joint_vertex_map={18: deltoid_vid},
        dependent_joint_indices=[17],
    )

    skin_w = _compute_smooth_skin_weights(verts, world_j, parent_indices, k=4)

    # Build RBF solvers for upperarm_l (joint 5) and thigh_l (joint 11)
    q_rest = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    q_arm_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, 0.0, 1.1]))).numpy()
    q_arm_fwd = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, 1.1, 0.0]))).numpy()
    q_leg_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([-1.1, 0.0, 0.0]))).numpy()

    rbf_solvers = [
        RBFSolverSpec(
            name="upperarm_l_rbf",
            driver_joint_indices=[5],
            pose_names=["rest", "arm_up", "arm_fwd"],
            target_quaternions=np.stack([[q_rest], [q_arm_up], [q_arm_fwd]], axis=0).astype(np.float32),
            pose_control_indices=[0, 1, 2],
            radius=0.85,
            kernel="gaussian",
            solver_type="interpolative",
            automatic_radius=False,
        ),
        RBFSolverSpec(
            name="thigh_l_rbf",
            driver_joint_indices=[11],
            pose_names=["rest", "leg_up"],
            target_quaternions=np.stack([[q_rest], [q_leg_up]], axis=0).astype(np.float32),
            pose_control_indices=[3, 4],
            radius=0.85,
            kernel="gaussian",
            solver_type="interpolative",
            automatic_radius=False,
        ),
    ]
    twist_swings = [
        TwistSwingSpec(
            name="forearm_l_twist",
            driver_joint=6,
            twist_axis="x",
            output_joints=[17],
            twist_weights=[0.5],
            swing_weights=[0.0],
        )
    ]
    rig_schema = RigSchema(rbf_solvers=rbf_solvers, twist_swings=twist_swings, with_joint_scaling=False)

    # Regions
    regions = [
        PatchSpec("torso", np.arange(ranges[0][0], ranges[0][1], dtype=np.int32), np.ones(ranges[0][1] - ranges[0][0], dtype=np.float32)),
        PatchSpec("arm_l", np.arange(ranges[1][0], ranges[1][1], dtype=np.int32), np.ones(ranges[1][1] - ranges[1][0], dtype=np.float32), symmetric_partner="arm_r"),
        PatchSpec("arm_r", np.arange(ranges[2][0], ranges[2][1], dtype=np.int32), np.ones(ranges[2][1] - ranges[2][0], dtype=np.float32), symmetric_partner="arm_l"),
        PatchSpec("leg_l", np.arange(ranges[3][0], ranges[3][1], dtype=np.int32), np.ones(ranges[3][1] - ranges[3][0], dtype=np.float32), symmetric_partner="leg_r"),
        PatchSpec("leg_r", np.arange(ranges[4][0], ranges[4][1], dtype=np.int32), np.ones(ranges[4][1] - ranges[4][0], dtype=np.float32), symmetric_partner="leg_l"),
    ]

    # Anthropometric measurements (torso ring indices: ring 1=hip, ring 2=waist, ring 4=chest)
    measurements = [
        MeasurementContourSpec("height", "height", [], axis=1),
        MeasurementContourSpec("hip_circ", "circumference", list(range(1 * n_seg, 2 * n_seg))),
        MeasurementContourSpec("waist_circ", "circumference", list(range(2 * n_seg, 3 * n_seg))),
        MeasurementContourSpec("chest_circ", "circumference", list(range(4 * n_seg, 5 * n_seg))),
        MeasurementContourSpec("shoulder_width", "distance", [5 * n_seg, 5 * n_seg + n_seg // 2]),
    ]

    # Key landmarks for coarse conform alignment
    landmarks = {
        "head_top": int(np.argmax(verts[:, 1])),
        "left_hand": int(np.argmax(verts[:, 0])),
        "right_hand": int(np.argmin(verts[:, 0])),
        "chest_front": 4 * n_seg + n_seg // 4,
        "pelvis_front": 1 * n_seg + n_seg // 4,
    }
    neck_seam = list(range(6 * n_seg, 7 * n_seg))

    return ArchetypeSpec(
        name="synthetic_humanoid_body",
        domain="body",
        up_axis="Y",
        vertices=verts,
        faces=faces,
        skeleton=skeleton,
        default_skin_weights=skin_w,
        rig_schema=rig_schema,
        regions=regions,
        measurements=measurements,
        landmarks=landmarks,
        neck_seam_vertices=neck_seam,
    )


def generate_synthetic_body_dataset(
    num_identities: int = 24,
    include_rom_poses: bool = True,
    seed: int = 42,
) -> BodyDataset:
    """Generate a diverse synthetic BodyDataset with shape-dependent skinning & RBF ROM deformations."""
    rng = np.random.default_rng(seed)
    arch = build_synthetic_body_archetype()
    base_v = arch.vertices
    skel = arch.skeleton
    J = skel.num_joints
    base_bind = forward_kinematics(
        torch.tensor(skel.rest_local_translations),
        torch.tensor(skel.rest_local_rotations_xyz),
        skel.parent_indices,
    ).numpy()
    base_wj = base_bind[:, :3, 3]

    rbf_layer = RBFLogicLayer(arch.rig_schema.rbf_solvers)
    ts_layer = TwistSwingLayer(arch.rig_schema.twist_swings)

    # 4 canonical ROM poses exercising upperarm_l and thigh_l
    rom_poses = []
    if include_rom_poses:
        for (j_idx, euler) in [
            (5, [0.0, 0.0, 1.0]),
            (5, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.5, 0.6]),
            (11, [-1.0, 0.0, 0.0]),
        ]:
            rot = np.zeros((J, 3), dtype=np.float32)
            rot[j_idx] = euler
            rom_poses.append(rot)

    samples: List[BodySample] = []
    for i in range(num_identities):
        # Latent biological shape factors
        h_scale = float(1.0 + rng.normal(0.0, 0.06))          # height
        weight = float(rng.normal(0.0, 0.14))                 # overall girth
        chest_b = float(rng.normal(0.0, 0.12))                # upper torso / muscle
        hip_b = float(rng.normal(0.0, 0.12))                  # lower torso / hip
        arm_len = float(1.0 + rng.normal(0.0, 0.06))          # arm length ratio
        leg_len = float(1.0 + rng.normal(0.0, 0.05))          # leg length ratio

        def deform_pts(pts: np.ndarray) -> np.ndarray:
            p = pts.copy()
            # Vertical proportioning
            below_hip = np.clip((0.90 - p[:, 1]) / 0.90, 0.0, 1.0)
            p[:, 1] *= h_scale * (1.0 + (leg_len - 1.0) * below_hip * 0.5)
            # Torso girth variation
            torso_w = np.exp(-((p[:, 1] - 1.12 * h_scale) / 0.30) ** 2) * (np.abs(p[:, 0]) < 0.25)
            chest_w = np.exp(-((p[:, 1] - 1.32 * h_scale) / 0.16) ** 2) * (np.abs(p[:, 0]) < 0.28)
            hip_w = np.exp(-((p[:, 1] - 0.92 * h_scale) / 0.16) ** 2) * (np.abs(p[:, 0]) < 0.25)
            girth = 1.0 + weight * 0.6 + torso_w * weight * 0.5 + chest_w * chest_b + hip_w * hip_b
            p[:, 0] *= np.where(np.abs(p[:, 0]) > 0.24, 1.0 + (arm_len - 1.0) * 0.7 + chest_b * 0.2, girth)
            p[:, 2] *= girth
            return p.astype(np.float32)

        v_i = deform_pts(base_v)
        j_i = deform_pts(base_wj)
        # Keep surface joint strictly on its surface vertex
        for sj, sv in skel.surface_joint_vertex_map.items():
            j_i[sj] = v_i[sv]

        sw_i = _compute_smooth_skin_weights(v_i, j_i, skel.parent_indices, k=4)

        # Generate multi-pose ROM frames with shape-dependent RBF corrective joint offsets
        pose_frames = []
        if rom_poses:
            loc_t = np.zeros_like(j_i)
            for jj, pp in enumerate(skel.parent_indices):
                loc_t[jj] = j_i[jj] if pp < 0 else (j_i[jj] - j_i[pp])
            loc_t_t = torch.tensor(loc_t, dtype=torch.float32)
            loc_r_t = torch.zeros_like(loc_t_t)
            _, inv_bind = compute_bind_matrices(loc_t_t, loc_r_t, skel.parent_indices)
            v_t = torch.tensor(v_i, dtype=torch.float32)
            sw_t = torch.tensor(sw_i, dtype=torch.float32)

            # Ground-truth shape-dependent corrective matrix (deltoid_corr_l lifts/shifts more for broader/muscular body!)
            muscle_factor = float(1.0 + 0.5 * weight + 0.8 * chest_b)
            gt_rbf_mat = torch.zeros(J * 6, arch.rig_schema.num_rbf_controls, dtype=torch.float32)
            # Pose 1 (arm_up) -> deltoid_corr_l (joint 18) shifts upward & inward
            gt_rbf_mat[18 * 6 + 1, 1] = 0.025 * muscle_factor
            gt_rbf_mat[18 * 6 + 0, 1] = -0.015 * muscle_factor
            # Pose 2 (arm_fwd) -> deltoid_corr_l shifts forward
            gt_rbf_mat[18 * 6 + 2, 2] = 0.022 * muscle_factor

            for rot_np in rom_poses:
                rot_t = torch.tensor(rot_np, dtype=torch.float32)
                rbf_act = rbf_layer(rot_t)
                rbf_delta = (gt_rbf_mat @ rbf_act).reshape(J, 6)
                dr = ts_layer(rot_t + rbf_delta[:, 3:6])
                wm = forward_kinematics(loc_t_t + rbf_delta[:, :3], loc_r_t + dr, skel.parent_indices)
                pv = lbs(v_t, sw_t, wm, inv_bind).numpy()
                pose_frames.append((rot_np.copy(), pv))

        samples.append(
            BodySample(
                sample_id=f"synth_body_{i:03d}",
                neutral_vertices=v_i,
                world_joints=j_i,
                skin_weights=sw_i,
                pose_frames=pose_frames,
            )
        )

    return BodyDataset(archetype=arch, samples=samples)


def build_synthetic_face_archetype() -> ArchetypeSpec:
    """Build a custom humanoid face ArchetypeSpec with eyes/teeth, 10 facial joints, 6 patches, and ARKit-style RigSchema."""
    # Sculpted ovoid head grid (radius ~0.095m x 0.12m x 0.105m)
    verts, faces = _make_sphere(np.array([0.0, 0.0, 0.0], dtype=np.float32), (0.095, 0.125, 0.105), n_lat=18, n_lon=24)

    # Sculpt basic nose bridge, brow ridge, cheekbones, chin on +Z front face
    front = np.clip(verts[:, 2] / 0.105, 0.0, 1.0)
    nose = np.exp(-((verts[:, 0] / 0.020) ** 2 + ((verts[:, 1] - 0.005) / 0.032) ** 2)) * front
    chin = np.exp(-((verts[:, 0] / 0.035) ** 2 + ((verts[:, 1] + 0.095) / 0.028) ** 2)) * front
    eye_l = np.exp(-(((verts[:, 0] - 0.033) / 0.018) ** 2 + ((verts[:, 1] - 0.025) / 0.014) ** 2)) * front
    eye_r = np.exp(-(((verts[:, 0] + 0.033) / 0.018) ** 2 + ((verts[:, 1] - 0.025) / 0.014) ** 2)) * front
    verts[:, 2] += 0.024 * nose + 0.012 * chin - 0.010 * (eye_l + eye_r)

    # Accessory meshes: left eye, right eye, teeth
    l_eye_v, l_eye_f = _make_sphere(np.array([0.033, 0.025, 0.075], dtype=np.float32), (0.012, 0.012, 0.012), 6, 8)
    r_eye_v, r_eye_f = _make_sphere(np.array([-0.033, 0.025, 0.075], dtype=np.float32), (0.012, 0.012, 0.012), 6, 8)
    teeth_v, teeth_f = _make_sphere(np.array([0.0, -0.048, 0.068], dtype=np.float32), (0.028, 0.012, 0.016), 5, 8)

    # 10-joint custom facial skeleton
    joint_names = [
        "head_root",       # 0
        "jaw",             # 1
        "brow_l",          # 2
        "brow_r",          # 3
        "eyelid_l",        # 4
        "eyelid_r",        # 5
        "mouth_corner_l",  # 6
        "mouth_corner_r",  # 7
        "lip_upper",       # 8
        "lip_lower",       # 9
    ]
    parent_indices = [-1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    world_j = np.array(
        [
            [0.0, 0.0, 0.0],          # head_root
            [0.0, -0.042, 0.020],     # jaw pivot
            [0.033, 0.048, 0.088],    # brow_l
            [-0.033, 0.048, 0.088],   # brow_r
            [0.033, 0.028, 0.090],    # eyelid_l
            [-0.033, 0.028, 0.090],   # eyelid_r
            [0.028, -0.048, 0.085],   # mouth_corner_l
            [-0.028, -0.048, 0.085],  # mouth_corner_r
            [0.0, -0.040, 0.096],     # lip_upper
            [0.0, -0.056, 0.092],     # lip_lower
        ],
        dtype=np.float32,
    )
    local_t = np.zeros_like(world_j)
    for j, p in enumerate(parent_indices):
        local_t[j] = world_j[j] if p < 0 else (world_j[j] - world_j[p])

    skeleton = SkeletonSpec(
        joint_names=joint_names,
        parent_indices=parent_indices,
        rest_local_translations=local_t,
        rest_local_rotations_xyz=np.zeros_like(local_t),
        core_joint_indices=list(range(len(joint_names))),
    )

    # Local facial skinning weights (head_root gets base weight; facial joints have localized Gaussian influence)
    V = verts.shape[0]
    J = len(joint_names)
    skin_w = np.zeros((V, J), dtype=np.float32)
    skin_w[:, 0] = 0.25
    # Jaw influences lower front face
    jaw_mask = np.clip((-verts[:, 1] - 0.035) / 0.05, 0.0, 1.0) * np.clip((verts[:, 2] + 0.02) / 0.08, 0.0, 1.0)
    skin_w[:, 1] = 1.6 * jaw_mask
    for j_idx in range(2, J):
        d = np.linalg.norm(verts - world_j[j_idx], axis=1)
        skin_w[:, j_idx] = 1.5 * np.exp(-((d / 0.026) ** 2))
    skin_w /= skin_w.sum(axis=1, keepdims=True) + 1e-8

    # 6 overlapping facial patches
    def make_patch(name: str, center: List[float], radius: float, partner: str | None = None) -> PatchSpec:
        c = np.asarray(center, dtype=np.float32)
        d = np.linalg.norm(verts - c, axis=1)
        w = np.exp(-((d / radius) ** 2)).astype(np.float32)
        idx = np.where(w > 0.05)[0].astype(np.int32)
        giz = int(np.argmin(d))
        return PatchSpec(name=name, vertex_indices=idx, weights=w[idx], symmetric_partner=partner, gizmo_vertex_index=giz)

    regions = [
        PatchSpec("cranium", np.arange(V, dtype=np.int32), np.full(V, 0.25, dtype=np.float32)),
        make_patch("eye_l", [0.035, 0.032, 0.088], 0.042, "eye_r"),
        make_patch("eye_r", [-0.035, 0.032, 0.088], 0.042, "eye_l"),
        make_patch("nose", [0.0, 0.005, 0.105], 0.038),
        make_patch("mouth", [0.0, -0.048, 0.092], 0.045),
        make_patch("jaw", [0.0, -0.085, 0.065], 0.055),
    ]

    # MetaHuman-style RigSchema:
    # GUI controls include bidirectional sliders (e.g. CTRL_mouth_smile_frown_l in [-1, 1])
    # mapped to unidirectional Raw Controls [0, 1], plus 2-way PSD corrective combos!
    gui_names = [
        "CTRL_jaw_open",           # [0, 1] -> jawOpen
        "CTRL_mouth_smile_frown_l",# [-1, 1] -> mouthSmile_L (+), mouthFrown_L (-)
        "CTRL_mouth_smile_frown_r",# [-1, 1] -> mouthSmile_R (+), mouthFrown_R (-)
        "CTRL_brow_l",             # [-1, 1] -> browUp_L (+), browDown_L (-)
        "CTRL_brow_r",             # [-1, 1] -> browUp_R (+), browDown_R (-)
        "CTRL_eye_blink_l",        # [0, 1] -> eyeBlink_L
        "CTRL_eye_blink_r",        # [0, 1] -> eyeBlink_R
    ]
    raw_names = [
        "jawOpen",       # 0
        "mouthSmile_L",  # 1
        "mouthFrown_L",  # 2
        "mouthSmile_R",  # 3
        "mouthFrown_R",  # 4
        "browUp_L",      # 5
        "browDown_L",    # 6
        "browUp_R",      # 7
        "browDown_R",    # 8
        "eyeBlink_L",    # 9
        "eyeBlink_R",    # 10
    ]
    gui_to_raw = [
        GuiToRawRule(0, 0, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(1, 1, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(1, 2, -1.0, 0.0, -1.0, 0.0),
        GuiToRawRule(2, 3, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(2, 4, -1.0, 0.0, -1.0, 0.0),
        GuiToRawRule(3, 5, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(3, 6, -1.0, 0.0, -1.0, 0.0),
        GuiToRawRule(4, 7, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(4, 8, -1.0, 0.0, -1.0, 0.0),
        GuiToRawRule(5, 9, 0.0, 1.0, 1.0, 0.0),
        GuiToRawRule(6, 10, 0.0, 1.0, 1.0, 0.0),
    ]
    # 2-way PSD corrective combos
    psd_rules = [
        PSDRule("jawOpen__mouthSmile_L", 0, [0, 1], [1.0, 1.0]),
        PSDRule("jawOpen__mouthSmile_R", 1, [0, 3], [1.0, 1.0]),
    ]
    animated_map_names = ["wrinkle_forehead", "wrinkle_nasolabial_l", "wrinkle_nasolabial_r"]
    animated_map_rules = [
        AnimatedMapRule("wrinkle_forehead", 5, 0, 0.0, 1.0, 0.5, 0.0),
        AnimatedMapRule("wrinkle_forehead", 7, 0, 0.0, 1.0, 0.5, 0.0),
        AnimatedMapRule("wrinkle_nasolabial_l", 1, 1, 0.0, 1.0, 1.0, 0.0),
        AnimatedMapRule("wrinkle_nasolabial_r", 3, 2, 0.0, 1.0, 1.0, 0.0),
    ]

    rig_schema = RigSchema(
        gui_control_names=gui_names,
        raw_control_names=raw_names,
        gui_to_raw_rules=gui_to_raw,
        psd_rules=psd_rules,
        animated_map_names=animated_map_names,
        animated_map_rules=animated_map_rules,
    )

    landmarks = {
        "nose_tip": int(np.argmax(verts[:, 2])),
        "chin": int(np.argmin(verts[:, 1])),
        "left_eye": int(np.argmin(np.linalg.norm(verts - np.array([0.033, 0.025, 0.095]), axis=1))),
        "right_eye": int(np.argmin(np.linalg.norm(verts - np.array([-0.033, 0.025, 0.095]), axis=1))),
        "mouth_center": int(np.argmin(np.linalg.norm(verts - np.array([0.0, -0.048, 0.095]), axis=1))),
    }

    return ArchetypeSpec(
        name="synthetic_humanoid_face",
        domain="face",
        up_axis="Y",
        vertices=verts,
        faces=faces,
        skeleton=skeleton,
        default_skin_weights=skin_w,
        rig_schema=rig_schema,
        regions=regions,
        landmarks=landmarks,
        accessories={
            "left_eye": (l_eye_v, l_eye_f),
            "right_eye": (r_eye_v, r_eye_f),
            "teeth": (teeth_v, teeth_f),
        },
    )


def generate_synthetic_face_dataset(num_identities: int = 20, seed: int = 123) -> FaceDataset:
    """Generate diverse FaceDataset with identity-correlated expressions (1-way + 2-way combos) & joints."""
    rng = np.random.default_rng(seed)
    arch = build_synthetic_face_archetype()
    base_v = arch.vertices
    skel = arch.skeleton
    J = skel.num_joints
    base_bind = forward_kinematics(
        torch.tensor(skel.rest_local_translations),
        torch.tensor(skel.rest_local_rotations_xyz),
        skel.parent_indices,
    ).numpy()
    base_wj = base_bind[:, :3, 3]
    base_sw = arch.default_skin_weights

    # Reference per-expression joint delta vectors (J, 6): [tx, ty, tz, rx, ry, rz]
    raw_names = arch.rig_schema.raw_control_names
    base_expr_j = {name: np.zeros((J, 6), dtype=np.float32) for name in raw_names}
    base_expr_j["jawOpen"][1, 3] = 0.38              # jaw rotates open around +X
    base_expr_j["jawOpen"][9, 1] = -0.004
    base_expr_j["mouthSmile_L"][6, :3] = [0.008, 0.009, -0.005]
    base_expr_j["mouthFrown_L"][6, :3] = [-0.002, -0.008, 0.002]
    base_expr_j["mouthSmile_R"][7, :3] = [-0.008, 0.009, -0.005]
    base_expr_j["mouthFrown_R"][7, :3] = [0.002, -0.008, 0.002]
    base_expr_j["browUp_L"][2, 1] = 0.007
    base_expr_j["browDown_L"][2, 1] = -0.006
    base_expr_j["browUp_R"][3, 1] = 0.007
    base_expr_j["browDown_R"][3, 1] = -0.006
    base_expr_j["eyeBlink_L"][4, 1] = -0.009
    base_expr_j["eyeBlink_R"][5, 1] = -0.009

    samples: List[FaceSample] = []
    for i in range(num_identities):
        # Identity latent factors
        face_w = float(1.0 + rng.normal(0.0, 0.08))    # face width
        face_h = float(1.0 + rng.normal(0.0, 0.07))    # face height
        nose_s = float(rng.normal(0.0, 0.007))         # nose protrusion
        jaw_w = float(rng.normal(0.0, 0.010))          # jaw breadth
        mouth_w = float(rng.normal(0.0, 0.006))        # mouth width

        def deform(pts: np.ndarray) -> np.ndarray:
            p = pts.copy()
            p[:, 0] *= face_w
            p[:, 1] *= face_h
            nose_m = np.exp(-((pts[:, 0] / 0.022) ** 2 + ((pts[:, 1] - 0.005) / 0.032) ** 2)) * (pts[:, 2] > 0.03)
            jaw_m = np.clip((-pts[:, 1] - 0.04) / 0.06, 0.0, 1.0)
            mouth_m = np.exp(-(((pts[:, 1] + 0.048) / 0.025) ** 2)) * (pts[:, 2] > 0.04)
            p[:, 2] += nose_s * nose_m
            p[:, 0] += np.sign(pts[:, 0]) * (jaw_w * jaw_m + mouth_w * mouth_m)
            return p.astype(np.float32)

        v_i = deform(base_v)
        j_i = deform(base_wj)
        loc_t = np.zeros_like(j_i)
        for jj, pp in enumerate(skel.parent_indices):
            loc_t[jj] = j_i[jj] if pp < 0 else (j_i[jj] - j_i[pp])
        loc_t_t = torch.tensor(loc_t, dtype=torch.float32)
        loc_r_t = torch.zeros_like(loc_t_t)
        _, inv_bind = compute_bind_matrices(loc_t_t, loc_r_t, skel.parent_indices)
        v_t = torch.tensor(v_i, dtype=torch.float32)
        sw_t = torch.tensor(base_sw, dtype=torch.float32)

        # Expressions correlate with face width & height (so GeneCode learns real structure!)
        expr_meshes: Dict[str, np.ndarray] = {}
        expr_scale = np.array([face_w, face_h, 1.0], dtype=np.float32)
        for ename, j_delta in base_expr_j.items():
            jd = j_delta.copy()
            jd[:, :3] *= expr_scale[None, :]
            wm = forward_kinematics(
                loc_t_t + torch.tensor(jd[:, :3]),
                loc_r_t + torch.tensor(jd[:, 3:6]),
                skel.parent_indices,
            )
            ev = lbs(v_t, sw_t, wm, inv_bind).numpy()
            # Add subtle nonlinear soft-tissue crease residual (blendshape component!)
            if "mouthSmile" in ename:
                side = 1.0 if ename.endswith("_L") else -1.0
                cheek = np.exp(-(((base_v[:, 0] - side * 0.042) / 0.022) ** 2 + ((base_v[:, 1] + 0.015) / 0.022) ** 2))
                ev[:, 2] += 0.004 * face_w * cheek * (base_v[:, 2] > 0.03)
            expr_meshes[ename] = ev.astype(np.float32)

        # Add 2-way combo expressions (jawOpen + mouthSmile_L/R) with realistic nonlinear corner pullback
        for side_tag, smile_name, corner_j in [("L", "mouthSmile_L", 6), ("R", "mouthSmile_R", 7)]:
            combo_name = f"jawOpen__{smile_name}"
            jd = base_expr_j["jawOpen"].copy() + base_expr_j[smile_name].copy()
            jd[:, :3] *= expr_scale[None, :]
            # Corrective pullback so corners don't over-stretch when jaw opens + smiles
            jd[corner_j, 1] -= 0.004 * face_h
            wm = forward_kinematics(
                loc_t_t + torch.tensor(jd[:, :3]),
                loc_r_t + torch.tensor(jd[:, 3:6]),
                skel.parent_indices,
            )
            ev = lbs(v_t, sw_t, wm, inv_bind).numpy()
            expr_meshes[combo_name] = ev.astype(np.float32)

        samples.append(
            FaceSample(
                sample_id=f"synth_face_{i:03d}",
                neutral_vertices=v_i,
                world_joints=j_i,
                expressions=expr_meshes,
                skin_weights=base_sw.copy(),
            )
        )

    return FaceDataset(archetype=arch, samples=samples)
