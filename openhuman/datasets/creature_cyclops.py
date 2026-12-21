"""Asymmetric Non-Humanoid Creature Archetype & Multi-Variant Generator: Cyclops One-Ear Horned Beast.

Demonstrates the unified OpenHumanStudio Dual-Track architecture on an extreme non-humanoid character:
- 1 giant central eyeball (eye_center + spherical upper/lower eyelids — NO bilateral eyes!)
- 1 asymmetric pointed right ear (ear_r_base -> ear_r_tip — NO left ear!)
- 1 asymmetric curved left horn (horn_l_base -> horn_l_tip — NO right horn!)
- Articulated beast jaw with 2 lower fangs, sculpted snout, heavy brow ridge, and neck/shoulder bust
- Custom 20-bone non-humanoid skeleton + clean smooth skinning weights
- Custom 16-curve + 2-PSD OpenRigLogic schema (eye0_blink, ear0_twitch, jaw_roar, snarl, ...)
- Supports BOTH Single-Archetype Rig mode (num_identities=1) AND Multi-Variant Species mode (num_identities>=2)
- Includes a paired Human ARKit-52 -> Cyclops-16 CurveRetargeter builder for live cross-species animation!
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch

from ..anim_driver.curve_retargeter import CurveRetargeter
from ..core.skinning import compute_bind_matrices, forward_kinematics, lbs
from ..core.specs import (
    AnimatedMapRule,
    ArchetypeSpec,
    ExpressionRegionSpec,
    GuiToRawRule,
    OrganSpec,
    PatchSpec,
    PSDRule,
    RigSchema,
    SkeletonProportionSpec,
    SkeletonSpec,
)
from .base import FaceDataset, FaceSample


CYCLOPS_RAW_CURVES: List[str] = [
    # Central Cyclops Eye (6)
    "eye0_blink",
    "eye0_wide",
    "eye0_lookUp",
    "eye0_lookDown",
    "eye0_lookLeft",
    "eye0_lookRight",
    # Heavy Brow Ridge (3)
    "brow_angry",
    "brow_raise",
    "brow_scowl",
    # Single Asymmetric Right Ear (3)
    "ear0_twitch",
    "ear0_fold",
    "ear0_perk",
    # Snout, Mouth & Jaw (4)
    "jaw_roar",
    "snarl",
    "mouth_grin",
    "cheek_puff",
]

CYCLOPS_GUI_CURVES: List[str] = [f"CTRL_{c}" for c in CYCLOPS_RAW_CURVES]

CYCLOPS_JOINT_NAMES: List[str] = [
    "root",          # 0
    "neck",          # 1
    "head",          # 2
    "eye_center",    # 3  (single giant central eyeball)
    "eyelid_upper",  # 4  (central upper lid pivot)
    "eyelid_lower",  # 5  (central lower lid pivot)
    "brow_center",   # 6
    "brow_l",        # 7
    "brow_r",        # 8
    "ear_r_base",    # 9  (single asymmetric right ear base)
    "ear_r_tip",     # 10 (single asymmetric right ear tip)
    "horn_l_base",   # 11 (single asymmetric left horn base)
    "horn_l_tip",    # 12 (single asymmetric left horn tip)
    "snout",         # 13
    "upper_lip",     # 14
    "cheek_l",       # 15
    "cheek_r",       # 16
    "jaw",           # 17
    "lower_lip",     # 18
    "chin",          # 19
]

CYCLOPS_PARENTS: List[int] = [
    -1,  # 0 root
    0,   # 1 neck
    1,   # 2 head
    2,   # 3 eye_center
    2,   # 4 eyelid_upper
    2,   # 5 eyelid_lower
    2,   # 6 brow_center
    2,   # 7 brow_l
    2,   # 8 brow_r
    2,   # 9 ear_r_base
    9,   # 10 ear_r_tip
    2,   # 11 horn_l_base
    11,  # 12 horn_l_tip
    2,   # 13 snout
    2,   # 14 upper_lip
    2,   # 15 cheek_l
    2,   # 16 cheek_r
    2,   # 17 jaw
    17,  # 18 lower_lip
    17,  # 19 chin
]


def _make_uv_sphere(
    center: np.ndarray,
    radius: float,
    n_lat: int = 18,
    n_lon: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a clean watertight UV sphere (poles merged, outward normals)."""
    verts: List[np.ndarray] = [center + np.array([0.0, radius, 0.0], dtype=np.float32)]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        y = np.cos(phi) * radius
        r_ring = np.sin(phi) * radius
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            x = r_ring * np.sin(theta)
            z = r_ring * np.cos(theta)
            verts.append(center + np.array([x, y, z], dtype=np.float32))
    verts.append(center + np.array([0.0, -radius, 0.0], dtype=np.float32))

    faces: List[Tuple[int, int, int]] = []
    # Top cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((0, 1 + j, 1 + jn))
    # Middle bands
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append((r0 + j, r1 + j, r1 + jn))
            faces.append((r0 + j, r1 + jn, r0 + jn))
    # Bottom cap
    bot = len(verts) - 1
    r_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((r_last + j, bot, r_last + jn))

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _make_tube_appendage(
    spine_pts: np.ndarray,  # (S, 3)
    radii_xy: np.ndarray,   # (S, 2) local (width, thickness)
    n_ring: int = 16,
    cap_tip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth swept organic tube (for ear, horn, or fang). Returns (V, F, s_param in [0,1])."""
    S = len(spine_pts)
    verts: List[np.ndarray] = []
    s_vals: List[float] = []

    # Build smooth parallel-transport frame along spine
    tangents = np.zeros_like(spine_pts)
    tangents[0] = spine_pts[1] - spine_pts[0]
    tangents[-1] = spine_pts[-1] - spine_pts[-2]
    for i in range(1, S - 1):
        tangents[i] = spine_pts[i + 1] - spine_pts[i - 1]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8

    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(tangents[0], ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u_vec = np.cross(tangents[0], ref)
    u_vec /= np.linalg.norm(u_vec) + 1e-8
    v_vec = np.cross(tangents[0], u_vec)
    v_vec /= np.linalg.norm(v_vec) + 1e-8

    for i in range(S):
        t = tangents[i]
        u_vec = u_vec - np.dot(u_vec, t) * t
        u_vec /= np.linalg.norm(u_vec) + 1e-8
        v_vec = np.cross(t, u_vec)
        v_vec /= np.linalg.norm(v_vec) + 1e-8
        rx, ry = float(radii_xy[i, 0]), float(radii_xy[i, 1])
        s_frac = float(i) / max(S - 1, 1)
        for j in range(n_ring):
            ang = 2.0 * np.pi * j / n_ring
            p = spine_pts[i] + np.cos(ang) * rx * u_vec + np.sin(ang) * ry * v_vec
            verts.append(p.astype(np.float32))
            s_vals.append(s_frac)

    faces: List[Tuple[int, int, int]] = []
    for i in range(S - 1):
        r0 = i * n_ring
        r1 = (i + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r0 + j, r1 + j, r1 + jn))
            faces.append((r0 + j, r1 + jn, r0 + jn))

    if cap_tip:
        tip_idx = len(verts)
        verts.append(spine_pts[-1].astype(np.float32))
        s_vals.append(1.0)
        r_last = (S - 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((r_last + j, tip_idx, r_last + jn))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(s_vals, dtype=np.float32),
    )


def _build_cyclops_head_shell(n_lat: int = 44, n_lon: int = 56) -> Tuple[np.ndarray, np.ndarray]:
    """Build high-resolution sculpted cyclops beast head & neck/bust shell (~2,400 verts, clean outward normals)."""
    eye_center = np.array([0.0, 0.048, 0.086], dtype=np.float32)
    r_eye = 0.031

    verts: List[np.ndarray] = []
    # Top pole
    verts.append(np.array([0.0, 0.148, -0.008], dtype=np.float32))

    for i in range(1, n_lat):
        u = float(i) / n_lat  # 0 (crown) -> 1 (base of bust)
        phi = np.pi * u

        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon  # 0 = +Z front, pi/2 = +X (character left), -pi/2 = -X (character right)
            sx = np.sin(phi) * np.sin(theta)
            sy = np.cos(phi)
            sz = np.sin(phi) * np.cos(theta)

            # Base cranium + jaw + neck bust shape
            if u < 0.72:
                # Cranium & face ellipsoid (broad muscular jaw, slightly tall cranium)
                x = sx * 0.106
                y = sy * 0.136 + 0.012
                z = sz * 0.118 - 0.006
            else:
                # Taper cleanly into neck & upper shoulders/bust
                t_neck = (u - 0.72) / 0.28  # 0 -> 1
                neck_r = 0.068 * (1.0 - 0.22 * np.sin(np.pi * t_neck)) + 0.052 * (t_neck ** 1.8)
                x = np.sin(theta) * neck_r * (1.0 + 0.35 * (t_neck ** 1.6))
                z = np.cos(theta) * neck_r * 0.90 - 0.014
                y = -0.072 - t_neck * 0.108

            # ---- Organic beast sculpting in canonical space ----
            # 1) Heavy overhanging brow ridge above central eye (y ~ 0.088, z > 0.04)
            brow_g = np.exp(-((x / 0.062) ** 2 + ((y - 0.088) / 0.019) ** 2)) * np.clip((z - 0.02) / 0.08, 0.0, 1.0)
            z += 0.024 * brow_g
            y += 0.006 * brow_g

            # 2) Prominent cheekbones on left & right
            for side in (-1.0, 1.0):
                ck_g = np.exp(-(((x - side * 0.068) / 0.032) ** 2 + ((y - 0.002) / 0.028) ** 2)) * np.clip(z / 0.09, 0.0, 1.0)
                x += side * 0.011 * ck_g
                z += 0.012 * ck_g

            # 3) Beastly snout / nose bridge below central eye (y ~ -0.002, z > 0.05)
            snout_g = np.exp(-((x / 0.034) ** 2 + ((y + 0.002) / 0.022) ** 2)) * np.clip((z - 0.03) / 0.08, 0.0, 1.0)
            z += 0.026 * snout_g
            # Pair of subtle nostril indents on snout
            for side in (-1.0, 1.0):
                nos_g = np.exp(-(((x - side * 0.014) / 0.007) ** 2 + ((y + 0.008) / 0.006) ** 2)) * np.clip((z - 0.06) / 0.05, 0.0, 1.0)
                z -= 0.009 * nos_g

            # 4) Upper & lower lips + wide deep beast mouth cavity (y ~ -0.044)
            mouth_x = np.exp(-((x / 0.058) ** 2)) * np.clip((z - 0.025) / 0.07, 0.0, 1.0)
            ulip_g = np.exp(-(((y + 0.028) / 0.009) ** 2)) * mouth_x
            llip_g = np.exp(-(((y + 0.058) / 0.010) ** 2)) * mouth_x
            slit_g = np.exp(-(((y + 0.043) / 0.0075) ** 2)) * np.exp(-((x / 0.048) ** 2)) * np.clip((z - 0.025) / 0.06, 0.0, 1.0)
            z += 0.018 * ulip_g + 0.017 * llip_g - 0.052 * slit_g

            # 5) Strong forward jaw & chin
            chin_g = np.exp(-((x / 0.045) ** 2 + ((y + 0.086) / 0.024) ** 2)) * np.clip((z - 0.01) / 0.09, 0.0, 1.0)
            z += 0.022 * chin_g
            y -= 0.008 * chin_g

            # 6) Central Cyclops Orbital Socket + Eyelid Rims around eye_center (0, 0.048, 0.086)
            if z > 0.035:
                dx = x - float(eye_center[0])
                dy = y - float(eye_center[1])
                r_xy = np.sqrt(dx * dx + (dy * 1.28) ** 2)
                # Deep orbital cavity behind eyeball opening so eyeball sits inside socket cleanly!
                if r_xy < 0.034:
                    t_open = np.cos(0.5 * np.pi * r_xy / 0.034) ** 1.4
                    z_target = float(eye_center[2]) - 0.010
                    z = z * (1.0 - t_open) + z_target * t_open
                # Raised upper & lower eyelid rims hugging the eyeball sphere (r ~ 0.033..0.046)
                rim_g = np.exp(-(((r_xy - 0.036) / 0.009) ** 2))
                z += 0.012 * rim_g

            # 7) Guarantee anterior facial skin outside orbital opening stays clear of eyeball sphere
            vec_e = np.array([x, y, z], dtype=np.float32) - eye_center
            dist_e = float(np.linalg.norm(vec_e))
            r_xy_cur = float(np.sqrt(vec_e[0] ** 2 + (vec_e[1] * 1.25) ** 2))
            if r_xy_cur >= 0.030 and vec_e[2] > 0.0 and dist_e < (r_eye + 0.0035):
                vec_e = vec_e / (dist_e + 1e-8) * (r_eye + 0.0035)
                x, y, z = float(eye_center[0] + vec_e[0]), float(eye_center[1] + vec_e[1]), float(eye_center[2] + vec_e[2])

            verts.append(np.array([x, y, z], dtype=np.float32))

    # Bottom cap pole
    verts.append(np.array([0.0, -0.180, -0.014], dtype=np.float32))

    faces: List[Tuple[int, int, int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((0, 1 + j, 1 + jn))
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append((r0 + j, r1 + j, r1 + jn))
            faces.append((r0 + j, r1 + jn, r0 + jn))
    bot = len(verts) - 1
    r_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((r_last + j, bot, r_last + jn))

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _build_cyclops_archetype_geometry() -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    np.ndarray,
]:
    """Assemble full asymmetric Cyclops creature mesh & part index slices + canonical world joints.

    Parts:
      - head_shell: sculpted cyclops head + socket + snout + jaw + neck bust
      - eyeball: 1 central giant eyeball (eye_center)
      - ear_r: 1 asymmetric pointed right ear (character's right = -X)
      - horn_l: 1 asymmetric curved left horn (character's left = +X)
      - fang_l, fang_r: 2 lower tusks protruding from jaw corners
    """
    v_head, f_head = _build_cyclops_head_shell()

    # 1) Single giant central eyeball
    eye_center = np.array([0.0, 0.048, 0.086], dtype=np.float32)
    v_eye, f_eye = _make_uv_sphere(eye_center, radius=0.031, n_lat=18, n_lon=24)

    # 2) Single asymmetric pointed RIGHT ear (-X side ONLY, deeply socketed into cranium!)
    ear_spine = np.array(
        [
            [-0.086, 0.030, -0.010],
            [-0.118, 0.038, -0.016],
            [-0.156, 0.054, -0.026],
            [-0.194, 0.075, -0.036],
            [-0.224, 0.096, -0.045],
        ],
        dtype=np.float32,
    )
    ear_radii = np.array(
        [
            [0.024, 0.013],
            [0.026, 0.011],
            [0.020, 0.008],
            [0.011, 0.005],
            [0.003, 0.002],
        ],
        dtype=np.float32,
    )
    v_ear, f_ear, ear_s = _make_tube_appendage(ear_spine, ear_radii, n_ring=16, cap_tip=True)

    # 3) Single asymmetric curved LEFT horn (+X side ONLY, deeply socketed into temple!)
    horn_spine = np.array(
        [
            [0.056, 0.104, 0.010],
            [0.082, 0.140, 0.020],
            [0.100, 0.180, 0.035],
            [0.104, 0.218, 0.055],
            [0.092, 0.248, 0.079],
        ],
        dtype=np.float32,
    )
    horn_radii = np.array(
        [
            [0.026, 0.024],
            [0.020, 0.019],
            [0.014, 0.013],
            [0.009, 0.009],
            [0.003, 0.003],
        ],
        dtype=np.float32,
    )
    v_horn, f_horn, horn_s = _make_tube_appendage(horn_spine, horn_radii, n_ring=16, cap_tip=True)

    # 4) Lower jaw tusks / fangs (attached to jaw bone, clearly visible at mouth corners!)
    fang_l_spine = np.array(
        [
            [0.030, -0.058, 0.096],
            [0.033, -0.040, 0.108],
            [0.031, -0.020, 0.112],
        ],
        dtype=np.float32,
    )
    fang_r_spine = fang_l_spine.copy()
    fang_r_spine[:, 0] *= -1.0
    fang_radii = np.array([[0.0095, 0.0095], [0.0065, 0.0065], [0.0020, 0.0020]], dtype=np.float32)
    v_fl, f_fl, _ = _make_tube_appendage(fang_l_spine, fang_radii, n_ring=10, cap_tip=True)
    v_fr, f_fr, _ = _make_tube_appendage(fang_r_spine, fang_radii, n_ring=10, cap_tip=True)

    # Concatenate parts cleanly into one manifold topology
    parts_v = [v_head, v_eye, v_ear, v_horn, v_fl, v_fr]
    parts_f = [f_head, f_eye, f_ear, f_horn, f_fl, f_fr]
    part_names = ["head_shell", "eyeball", "ear_r", "horn_l", "fang_l", "fang_r"]

    part_indices: Dict[str, np.ndarray] = {}
    all_v = []
    all_f = []
    offset = 0
    for pname, pv, pf in zip(part_names, parts_v, parts_f):
        part_indices[pname] = np.arange(offset, offset + len(pv), dtype=np.int32)
        all_v.append(pv)
        all_f.append(pf + offset)
        offset += len(pv)

    part_indices["ear_r_s"] = ear_s
    part_indices["horn_l_s"] = horn_s

    vertices = np.concatenate(all_v, axis=0).astype(np.float32)
    faces = np.concatenate(all_f, axis=0).astype(np.int32)

    # Canonical 20 world joint positions matching the sculpted anatomy
    world_joints = np.array(
        [
            [0.000, -0.175, -0.014],  # 0 root
            [0.000, -0.105, -0.012],  # 1 neck
            [0.000,  0.015,  0.000],  # 2 head
            [0.000,  0.048,  0.086],  # 3 eye_center (exact sphere center!)
            [0.000,  0.048,  0.086],  # 4 eyelid_upper (rotates around eyeball center!)
            [0.000,  0.048,  0.086],  # 5 eyelid_lower (rotates around eyeball center!)
            [0.000,  0.090,  0.108],  # 6 brow_center
            [0.042,  0.086,  0.094],  # 7 brow_l
            [-0.042, 0.086,  0.094],  # 8 brow_r
            [-0.102, 0.034, -0.014],  # 9 ear_r_base
            [-0.172, 0.062, -0.030],  # 10 ear_r_tip
            [0.068,  0.118,  0.016],  # 11 horn_l_base
            [0.104,  0.194,  0.040],  # 12 horn_l_tip
            [0.000, -0.002,  0.128],  # 13 snout
            [0.000, -0.030,  0.122],  # 14 upper_lip
            [0.072,  0.000,  0.086],  # 15 cheek_l
            [-0.072, 0.000,  0.086],  # 16 cheek_r
            [0.000, -0.038,  0.032],  # 17 jaw (hinge pivot behind mouth!)
            [0.000, -0.056,  0.118],  # 18 lower_lip
            [0.000, -0.088,  0.106],  # 19 chin
        ],
        dtype=np.float32,
    )
    return vertices, faces, part_indices, world_joints


def _build_cyclops_skin_weights(
    vertices: np.ndarray,
    part_indices: Dict[str, np.ndarray],
    world_joints: np.ndarray,
) -> np.ndarray:
    """Compute clean anatomical skinning weights (V, 20) with strict rigid islands for eyeball, ear, horn, fangs."""
    V = vertices.shape[0]
    J = len(CYCLOPS_JOINT_NAMES)
    sw = np.zeros((V, J), dtype=np.float32)

    # 1) Head shell smooth anatomical skinning
    hi = part_indices["head_shell"]
    vh = vertices[hi]
    eye_c = world_joints[3]

    # Default head weight
    sw[hi, 2] = 0.55

    # Neck & lower bust -> root / neck
    neck_w = np.clip((-0.072 - vh[:, 1]) / 0.095, 0.0, 1.0)
    root_w = np.clip((-0.125 - vh[:, 1]) / 0.055, 0.0, 1.0)
    sw[hi, 0] = root_w * 1.8
    sw[hi, 1] = neck_w * (1.0 - root_w) * 1.6

    # Upper & lower central eyelid rims (crisp high-authority lid ring around central eye socket!)
    dx = vh[:, 0] - eye_c[0]
    dy = vh[:, 1] - eye_c[1]
    dz = vh[:, 2] - eye_c[2]
    r_xy = np.sqrt(dx * dx + (dy * 1.25) ** 2)
    in_lid_ring = (dz > -0.020) & (r_xy < 0.054)
    lid_band = np.exp(-(((r_xy - 0.034) / 0.013) ** 2))
    ulid_w = np.where(in_lid_ring & (dy >= -0.002), lid_band * np.clip((dy + 0.004) / 0.012, 0.0, 1.0), 0.0)
    llid_w = np.where(in_lid_ring & (dy < 0.002), lid_band * np.clip((0.004 - dy) / 0.012, 0.0, 1.0), 0.0)
    sw[hi, 4] = ulid_w * 4.5
    sw[hi, 5] = llid_w * 4.0
    # Reduce head damping directly on lid margins so eyelids close cleanly!
    lid_dom = np.clip(ulid_w + llid_w, 0.0, 1.0)
    sw[hi, 2] *= (1.0 - 0.85 * lid_dom)

    # Surface facial muscle bones (brow, snout, upper_lip, cheeks)
    for j_idx, sigma in [(6, 0.028), (7, 0.030), (8, 0.030), (13, 0.028), (14, 0.026), (15, 0.034), (16, 0.034)]:
        d = np.linalg.norm(vh - world_joints[j_idx][None, :], axis=1)
        w = np.exp(-((d / sigma) ** 2))
        if j_idx == 14:
            # Upper lip strictly above mouth crease y > -0.043
            w *= np.clip((vh[:, 1] + 0.043) / 0.010, 0.0, 1.0)
        sw[hi, j_idx] = w * 1.8

    # Jaw, lower lip, and chin (crisp crisp separation strictly below mouth slit y < -0.043!)
    below_mouth = np.clip((-0.043 - vh[:, 1]) / 0.009, 0.0, 1.0) * np.clip((vh[:, 2] + 0.005) / 0.045, 0.0, 1.0) * np.clip((vh[:, 1] + 0.118) / 0.026, 0.0, 1.0)
    d_llip = np.linalg.norm(vh - world_joints[18][None, :], axis=1)
    d_chin = np.linalg.norm(vh - world_joints[19][None, :], axis=1)
    sw[hi, 17] = below_mouth * 4.5
    sw[hi, 18] = below_mouth * np.exp(-((d_llip / 0.026) ** 2)) * 3.5
    sw[hi, 19] = below_mouth * np.exp(-((d_chin / 0.028) ** 2)) * 2.5
    # Release head anchor on lower jaw so jaw_roar opens WIDE without fighting head bone!
    sw[hi, 2] *= (1.0 - 0.92 * below_mouth)

    # 2) Central giant eyeball: 100% rigid to eye_center (joint 3)
    sw[part_indices["eyeball"], 3] = 1.0

    # 3) Asymmetric right ear: base anchored strictly to ear_r_base/head, shaft smoothly stretches to ear_r_tip!
    ei = part_indices["ear_r"]
    es = part_indices["ear_r_s"]
    sw[ei, 2] = np.clip(1.0 - es * 4.0, 0.0, 0.85)
    t_tip_e = np.clip((es - 0.12) / 0.78, 0.0, 1.0)
    sw[ei, 9] = (1.0 - t_tip_e) * (1.0 - sw[ei, 2])
    sw[ei, 10] = t_tip_e * (1.0 - sw[ei, 2])

    # 4) Asymmetric left horn: base anchored strictly to head/horn_l_base, shaft smoothly stretches to horn_l_tip!
    hni = part_indices["horn_l"]
    hns = part_indices["horn_l_s"]
    sw[hni, 2] = np.clip(1.0 - hns * 4.0, 0.0, 0.85)
    t_tip_h = np.clip((hns - 0.12) / 0.78, 0.0, 1.0)
    sw[hni, 11] = (1.0 - t_tip_h) * (1.0 - sw[hni, 2])
    sw[hni, 12] = t_tip_h * (1.0 - sw[hni, 2])

    # 5) Lower fangs: 100% rigid to jaw (joint 17)
    sw[part_indices["fang_l"], 17] = 1.0
    sw[part_indices["fang_r"], 17] = 1.0

    # Normalize every row cleanly
    rs = sw.sum(axis=1, keepdims=True)
    sw = np.where(rs > 1e-8, sw / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
    return sw


def _build_cyclops_patches(
    vertices: np.ndarray,
    sw: np.ndarray,
    part_indices: Dict[str, np.ndarray],
) -> List[PatchSpec]:
    """Build 8 crisp, leak-free non-humanoid anatomical patches (with asymmetric organs having symmetric_partner=None)."""
    V = vertices.shape[0]
    eyeball_mask = np.zeros(V, dtype=bool)
    eyeball_mask[part_indices["eyeball"]] = True
    ear_mask = np.zeros(V, dtype=bool)
    ear_mask[part_indices["ear_r"]] = True
    horn_mask = np.zeros(V, dtype=bool)
    horn_mask[part_indices["horn_l"]] = True
    fang_mask = np.zeros(V, dtype=bool)
    fang_mask[part_indices["fang_l"]] = True
    fang_mask[part_indices["fang_r"]] = True

    def make_patch(name: str, raw_w: np.ndarray, threshold: float = 0.05) -> PatchSpec:
        w = np.clip(raw_w.astype(np.float32), 0.0, 1.0)
        idx = np.where(w > threshold)[0].astype(np.int32)
        if len(idx) == 0:
            idx = np.array([0], dtype=np.int32)
            w_sub = np.array([1.0], dtype=np.float32)
        else:
            w_sub = w[idx]
        gizmo_v = int(idx[int(np.argmax(w_sub))])
        return PatchSpec(
            name=name,
            vertex_indices=idx,
            weights=w_sub,
            symmetric_partner=None,  # Non-humanoid asymmetric anatomy!
            gizmo_vertex_index=gizmo_v,
        )

    # 1) cyclops_eye (single central eyeball + upper/lower lids)
    w_eye = np.clip((sw[:, 3] + sw[:, 4] + sw[:, 5]) * 1.4, 0.0, 1.0)
    w_eye[eyeball_mask] = 1.0
    # 2) brow_ridge
    w_brow = np.clip((sw[:, 6] + sw[:, 7] + sw[:, 8]) * 1.35, 0.0, 1.0)
    w_brow[eyeball_mask | ear_mask | horn_mask] = 0.0
    # 3) ear_r (single asymmetric right ear!)
    w_ear = np.zeros(V, dtype=np.float32)
    w_ear[ear_mask] = 1.0
    # 4) horn_l (single asymmetric left horn!)
    w_horn = np.zeros(V, dtype=np.float32)
    w_horn[horn_mask] = 1.0
    # 5) snout_nose
    w_snout = np.clip(sw[:, 13] * 1.5, 0.0, 1.0)
    w_snout[eyeball_mask | ear_mask | horn_mask | fang_mask] = 0.0
    # 6) mouth_upper (upper lip + cheeks)
    w_mup = np.clip((sw[:, 14] + sw[:, 15] + sw[:, 16]) * 1.35, 0.0, 1.0)
    w_mup[eyeball_mask | ear_mask | horn_mask | fang_mask] = 0.0
    # 7) jaw_chin (jaw + lower lip + chin + fangs)
    w_jaw = np.clip((sw[:, 17] + sw[:, 18] + sw[:, 19]) * 1.4, 0.0, 1.0)
    w_jaw[fang_mask] = 1.0
    w_jaw[eyeball_mask | ear_mask | horn_mask] = 0.0

    # 8) cranium_neck (clean residual shell not owned by active facial/organ patches)
    feat_sum = w_eye + w_brow + w_ear + w_horn + w_snout + w_mup + w_jaw
    w_cran = np.clip(1.0 - feat_sum, 0.0, 1.0)
    w_cran[eyeball_mask | ear_mask | horn_mask | fang_mask] = 0.0

    return [
        make_patch("cranium_neck", w_cran, threshold=0.02),
        make_patch("cyclops_eye", w_eye),
        make_patch("brow_ridge", w_brow),
        make_patch("ear_r", w_ear),
        make_patch("horn_l", w_horn),
        make_patch("snout_nose", w_snout),
        make_patch("mouth_upper", w_mup),
        make_patch("jaw_chin", w_jaw),
    ]


def _build_cyclops_rig_schema() -> Tuple[RigSchema, List[ExpressionRegionSpec]]:
    """Build custom 16-raw + 2-PSD OpenRigLogic schema for the Cyclops creature."""
    gui_to_raw = [
        GuiToRawRule(gui_index=i, raw_index=i, from_val=0.0, to_val=1.0, slope=1.0, cut=0.0)
        for i in range(len(CYCLOPS_RAW_CURVES))
    ]
    raw_idx = {n: i for i, n in enumerate(CYCLOPS_RAW_CURVES)}
    psd_rules = [
        PSDRule(
            name="jaw_roar__snarl",
            psd_index=0,
            input_control_indices=[raw_idx["jaw_roar"], raw_idx["snarl"]],
            weights=[1.0, 1.0],
        ),
        PSDRule(
            name="brow_angry__eye0_blink",
            psd_index=1,
            input_control_indices=[raw_idx["brow_angry"], raw_idx["eye0_blink"]],
            weights=[1.0, 1.0],
        ),
    ]
    anim_map_names = ["WM_brow_furrow", "WM_snout_scrunch", "WM_jaw_strain"]
    anim_map_rules = [
        AnimatedMapRule("WM_brow_furrow", raw_idx["brow_angry"], 0, 0.0, 1.0, 1.0, 0.0),
        AnimatedMapRule("WM_snout_scrunch", raw_idx["snarl"], 1, 0.0, 1.0, 1.0, 0.0),
        AnimatedMapRule("WM_jaw_strain", raw_idx["jaw_roar"], 2, 0.0, 1.0, 1.0, 0.0),
    ]
    schema = RigSchema(
        gui_control_names=list(CYCLOPS_GUI_CURVES),
        raw_control_names=list(CYCLOPS_RAW_CURVES),
        gui_to_raw_rules=gui_to_raw,
        psd_rules=psd_rules,
        animated_map_names=anim_map_names,
        animated_map_rules=anim_map_rules,
        with_joint_scaling=False,
    )
    expr_regions = [
        ExpressionRegionSpec(
            name="cyclops_eye",
            gui_control_names=[f"CTRL_{c}" for c in CYCLOPS_RAW_CURVES[:6]],
            joint_indices=[3, 4, 5],
        ),
        ExpressionRegionSpec(
            name="brow_ridge",
            gui_control_names=[f"CTRL_{c}" for c in CYCLOPS_RAW_CURVES[6:9]],
            joint_indices=[6, 7, 8],
        ),
        ExpressionRegionSpec(
            name="ear_right",
            gui_control_names=[f"CTRL_{c}" for c in CYCLOPS_RAW_CURVES[9:12]],
            joint_indices=[9, 10],
        ),
        ExpressionRegionSpec(
            name="snout_jaw",
            gui_control_names=[f"CTRL_{c}" for c in CYCLOPS_RAW_CURVES[12:]],
            joint_indices=[13, 14, 15, 16, 17, 18, 19],
        ),
    ]
    return schema, expr_regions


def _synthesize_cyclops_expressions(
    v0: np.ndarray,
    skel: SkeletonSpec,
    sw: np.ndarray,
    part_indices: Dict[str, np.ndarray],
    scale_jitter: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Synthesize clean, anatomically calibrated expression meshes (bones + spherical lid wrap + fleshy residuals)."""
    J = skel.num_joints
    v0_t = torch.tensor(v0, dtype=torch.float32)
    sw_t = torch.tensor(sw, dtype=torch.float32)
    rest_t = torch.tensor(skel.rest_local_translations, dtype=torch.float32)
    rest_r = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32)
    wm_bind, inv_bind = compute_bind_matrices(rest_t, rest_r, skel.parent_indices)
    wj = wm_bind[:, :3, 3].numpy()

    eyeball_mask = np.zeros(len(v0), dtype=bool)
    eyeball_mask[part_indices["eyeball"]] = True
    eye_c = wj[3]
    r_eye = float(np.max(np.linalg.norm(v0[part_indices["eyeball"]] - eye_c[None, :], axis=1)))

    def eval_pose(
        dt: Dict[int, Tuple[float, float, float]] = {},
        dr: Dict[int, Tuple[float, float, float]] = {},
        extra_v: np.ndarray | None = None,
    ) -> np.ndarray:
        dt_arr = torch.zeros((J, 3), dtype=torch.float32)
        dr_arr = torch.zeros((J, 3), dtype=torch.float32)
        for j_i, val in dt.items():
            dt_arr[j_i] = torch.tensor(val, dtype=torch.float32) * scale_jitter
        for j_i, val in dr.items():
            dr_arr[j_i] = torch.tensor(val, dtype=torch.float32) * scale_jitter
        wm = forward_kinematics(rest_t + dt_arr, rest_r + dr_arr, skel.parent_indices)
        v_in = v0_t if extra_v is None else (v0_t + torch.tensor(extra_v, dtype=torch.float32))
        out = lbs(v_in, sw_t, wm, inv_bind).numpy().astype(np.float32)
        return out

    exprs: Dict[str, np.ndarray] = {}

    # 1) eye0_blink: TRUE FULL spherical eyelid-sliding closure over giant central eyeball (0 sclera gap, 0 clipping!)
    blink_v = eval_pose(dr={4: (0.78, 0.0, 0.0), 5: (-0.42, 0.0, 0.0)})
    # Pull anterior orbital upper/lower eyelid margins smoothly to meet at the horizontal seam y_seam = eye_c[1] - 0.004
    hi = part_indices["head_shell"]
    vh0 = v0[hi]
    dx0 = vh0[:, 0] - eye_c[0]
    dy0 = vh0[:, 1] - eye_c[1]
    dz0 = vh0[:, 2] - eye_c[2]
    r_xy0 = np.sqrt(dx0 * dx0 + (dy0 * 1.25) ** 2)
    y_seam = float(eye_c[1]) - 0.004
    min_r = r_eye + 0.0032
    # Select anterior orbital zone covering upper & lower eyelids
    orbit_m = (dz0 > -0.018) & (r_xy0 < 0.048) & (np.abs(dx0) < 0.044)
    orb_idx = hi[orbit_m]
    for vi in orb_idx:
        p0 = v0[vi]
        p = blink_v[vi].copy()
        dx = float(p0[0] - eye_c[0])
        dy = float(p0[1] - eye_c[1])
        r_xy = float(np.sqrt(dx * dx + (dy * 1.25) ** 2))
        # Smooth curtain pull towards horizontal lash seam along the eyeball sphere!
        t_curtain = float(np.clip(1.0 - max(r_xy - 0.026, 0.0) / 0.022, 0.0, 1.0)) ** 1.1
        y_target = y_seam + (0.0005 if dy >= 0.0 else -0.0005)
        p[1] = p[1] * (1.0 - 0.88 * t_curtain) + y_target * (0.88 * t_curtain)
        # Project cleanly onto spherical clearance envelope in front of giant eyeball
        vec = p - eye_c
        d_xy2 = float(vec[0] ** 2 + vec[1] ** 2)
        if d_xy2 < (min_r * 0.995) ** 2:
            z_sphere = float(eye_c[2]) + float(np.sqrt(max(min_r * min_r - d_xy2, 1e-6)))
            p[2] = max(float(p[2]), z_sphere * t_curtain + float(p[2]) * (1.0 - t_curtain))
        # Strict sphere clearance guarantee
        vec2 = p - eye_c
        d2 = float(np.linalg.norm(vec2))
        if vec2[2] > 0.0 and d2 < min_r:
            p = eye_c + vec2 / (d2 + 1e-8) * min_r
        blink_v[vi] = p.astype(np.float32)
    exprs["eye0_blink"] = blink_v

    # 2) eye0_wide
    exprs["eye0_wide"] = eval_pose(dr={4: (-0.24, 0.0, 0.0), 5: (0.14, 0.0, 0.0)})

    # 3-6) Central cyclops eyeball gaze (pure rigid rotation of eye_center!)
    exprs["eye0_lookUp"] = eval_pose(dr={3: (-0.34, 0.0, 0.0), 4: (-0.12, 0.0, 0.0)})
    exprs["eye0_lookDown"] = eval_pose(dr={3: (0.34, 0.0, 0.0), 4: (0.14, 0.0, 0.0)})
    exprs["eye0_lookLeft"] = eval_pose(dr={3: (0.0, 0.36, 0.0)})
    exprs["eye0_lookRight"] = eval_pose(dr={3: (0.0, -0.36, 0.0)})

    # 7-9) Heavy brow ridge
    exprs["brow_angry"] = eval_pose(
        dt={6: (0.0, -0.012, 0.006), 7: (-0.005, -0.008, 0.004), 8: (0.005, -0.008, 0.004)},
        dr={7: (0.0, 0.0, -0.18), 8: (0.0, 0.0, 0.18)},
    )
    exprs["brow_raise"] = eval_pose(
        dt={6: (0.0, 0.015, 0.003), 7: (0.0, 0.013, 0.002), 8: (0.0, 0.013, 0.002)},
    )
    exprs["brow_scowl"] = eval_pose(
        dt={6: (0.0, -0.010, -0.002), 7: (0.0, 0.007, 0.002), 8: (0.0, -0.009, 0.002)},
    )

    # 10-12) Single asymmetric right ear animations (2-bone chain!)
    exprs["ear0_twitch"] = eval_pose(dr={9: (0.0, 0.28, 0.22), 10: (0.0, 0.18, 0.26)})
    exprs["ear0_fold"] = eval_pose(dr={9: (0.18, -0.42, -0.36), 10: (0.12, -0.25, -0.32)})
    exprs["ear0_perk"] = eval_pose(dr={9: (-0.12, 0.15, 0.38), 10: (-0.08, 0.08, 0.22)})

    # 13-16) Snout, mouth & ferocious WIDE beast jaw roar
    exprs["jaw_roar"] = eval_pose(
        dr={17: (0.62, 0.0, 0.0), 18: (0.14, 0.0, 0.0)},
        dt={14: (0.0, 0.013, 0.007), 18: (0.0, -0.012, 0.004), 19: (0.0, -0.010, 0.002)},
    )
    exprs["snarl"] = eval_pose(
        dt={13: (0.0, 0.012, 0.006), 14: (0.0, 0.017, 0.009), 15: (0.006, 0.011, 0.006), 16: (-0.006, 0.011, 0.006)},
    )
    exprs["mouth_grin"] = eval_pose(
        dt={15: (0.012, 0.012, -0.006), 16: (-0.012, 0.012, -0.006), 14: (0.0, 0.006, 0.004)},
    )
    puff_extra = np.zeros_like(v0)
    ck_w = np.clip(sw[:, 15] + sw[:, 16], 0.0, 1.0)
    puff_extra[:, 0] = np.sign(v0[:, 0]) * ck_w * 0.016
    puff_extra[:, 2] = ck_w * 0.012
    exprs["cheek_puff"] = eval_pose(
        dt={15: (0.010, 0.0, 0.008), 16: (-0.010, 0.0, 0.008)},
        extra_v=puff_extra,
    )

    # PSD Combos (nonlinear ferocious corrective shapes!)
    roar_snarl_extra = np.zeros_like(v0)
    roar_snarl_extra[:, 2] = np.clip(sw[:, 13] + sw[:, 14], 0.0, 1.0) * 0.009
    exprs["jaw_roar__snarl"] = eval_pose(
        dr={17: (0.68, 0.0, 0.0), 18: (0.16, 0.0, 0.0)},
        dt={13: (0.0, 0.015, 0.010), 14: (0.0, 0.022, 0.012), 15: (0.009, 0.013, 0.007), 16: (-0.009, 0.013, 0.007), 18: (0.0, -0.014, 0.005)},
        extra_v=roar_snarl_extra,
    )
    exprs["brow_angry__eye0_blink"] = eval_pose(
        dt={6: (0.0, -0.015, 0.007), 7: (-0.006, -0.010, 0.005), 8: (0.006, -0.010, 0.005)},
        dr={4: (0.44, 0.0, 0.0), 5: (-0.25, 0.0, 0.0), 7: (0.0, 0.0, -0.22), 8: (0.0, 0.0, 0.22)},
    )
    return exprs


def build_cyclops_creature_dataset(
    num_identities: int = 20,
    seed: int = 2026,
) -> FaceDataset:
    """Generate the Asymmetric Cyclops One-Ear Horned Creature dataset.

    Works seamlessly for BOTH:
      - num_identities == 1: Single-Archetype Creature Rig mode (0 PCA modes; Gizmos + Bone Proportions + RigLogic!)
      - num_identities >= 2: Multi-Variant Species mode (full Patch PCA + GeneCode + Adaptive SkinPCA + RigLogic!)
    """
    rng = np.random.default_rng(seed)
    v0, faces, part_indices, wj0 = _build_cyclops_archetype_geometry()
    sw0 = _build_cyclops_skin_weights(v0, part_indices, wj0)
    patches = _build_cyclops_patches(v0, sw0, part_indices)
    schema, expr_regions = _build_cyclops_rig_schema()

    J = len(CYCLOPS_JOINT_NAMES)
    local_t0 = np.array(
        [wj0[j] if p < 0 else (wj0[j] - wj0[p]) for j, p in enumerate(CYCLOPS_PARENTS)],
        dtype=np.float32,
    )
    skel0 = SkeletonSpec(
        joint_names=list(CYCLOPS_JOINT_NAMES),
        parent_indices=list(CYCLOPS_PARENTS),
        rest_local_translations=local_t0,
        rest_local_rotations_xyz=np.zeros((J, 3), dtype=np.float32),
        core_joint_indices=list(range(J)),
    )

    organs = [
        OrganSpec(
            name="cyclops_eye",
            kind="eyeball",
            joint_names=["eye_center"],
            surrounding_joint_names=["eyelid_upper", "eyelid_lower"],
            rigid_body=True,
            pure_rotation=True,
            max_rot_rad=0.55,
            front_axis=[0.0, 0.0, 1.0],
            contact_clamped_controls=["CTRL_eye0_blink", "eye0_blink"],
            color_rgb=[0.96, 0.94, 0.87],
            iris_rgb=[0.88, 0.38, 0.10],
        ),
        OrganSpec(
            name="ear_right",
            kind="ear",
            joint_names=["ear_r_base", "ear_r_tip"],
            rigid_body=False,
            pure_rotation=False,
            max_rot_rad=0.75,
        ),
        OrganSpec(
            name="horn_left",
            kind="horn",
            joint_names=["horn_l_base", "horn_l_tip"],
            rigid_body=True,
            pure_rotation=False,
            max_rot_rad=0.35,
            color_rgb=[0.84, 0.79, 0.68],
        ),
        OrganSpec(
            name="jaw_beast",
            kind="jaw",
            joint_names=["jaw"],
            rigid_body=False,
            pure_rotation=False,
            max_rot_rad=0.72,
        ),
        OrganSpec(
            name="fangs",
            kind="fang",
            joint_names=["jaw"],
            rigid_body=True,
            pure_rotation=False,
            max_rot_rad=0.72,
            color_rgb=[0.96, 0.94, 0.86],
        ),
    ]

    # Only scale CHILD tip/distal bones so root attachments (ear_r_base=9, horn_l_base=11, jaw=17) NEVER detach from skull!
    skel_proportions = [
        SkeletonProportionSpec(name="ear_r_length", joint_indices=[10], scale_axes=[0, 1, 2], min_scale=0.55, max_scale=1.75),
        SkeletonProportionSpec(name="horn_l_length", joint_indices=[12], scale_axes=[0, 1, 2], min_scale=0.50, max_scale=1.80),
        SkeletonProportionSpec(name="jaw_depth", joint_indices=[18, 19], scale_axes=[1, 2], min_scale=0.70, max_scale=1.45),
        SkeletonProportionSpec(name="snout_length", joint_indices=[13, 14], scale_axes=[2], min_scale=0.65, max_scale=1.55),
        SkeletonProportionSpec(name="neck_length", joint_indices=[1, 2], scale_axes=[1], min_scale=0.70, max_scale=1.45),
    ]

    archetype = ArchetypeSpec(
        name="Cyclops_OneEar_Horned_Creature",
        domain="creature",
        up_axis="Y",
        vertices=v0,
        faces=faces,
        skeleton=skel0,
        default_skin_weights=sw0,
        rig_schema=schema,
        regions=patches,
        skeleton_proportions=skel_proportions,
        expression_regions=expr_regions,
        character_type="creature",
        symmetry_mode="asymmetric",
        organs=organs,
        locked_expression_joints=["root", "neck", "head", "horn_l_base", "horn_l_tip"],
        base_region_names=["cranium_neck"],
    )

    samples: List[FaceSample] = []
    eyeball_idx = part_indices["eyeball"]
    ear_idx = part_indices["ear_r"]
    horn_idx = part_indices["horn_l"]
    fang_l_idx = part_indices["fang_l"]
    fang_r_idx = part_indices["fang_r"]

    for i in range(num_identities):
        if i == 0:
            # Identity 0 is always the canonical mother archetype rig
            v_i = v0.copy()
            wj_i = wj0.copy()
            sem = {"ferocity": 0.5, "bulk": 0.5, "ear_size": 0.5, "horn_curve": 0.5, "eye_size": 0.5}
            exprs = _synthesize_cyclops_expressions(v_i, skel0, sw0, part_indices, scale_jitter=1.0)
        else:
            # Multi-variant species diversity (varying bulk, brow/snout ferocity, ear length, horn curl, eye size)
            ferocity = float(rng.uniform(0.1, 0.95))
            bulk = float(rng.uniform(0.1, 0.95))
            ear_size = float(rng.uniform(0.1, 0.95))
            horn_curve = float(rng.uniform(0.1, 0.95))
            eye_size = float(rng.uniform(0.15, 0.90))
            sem = {
                "ferocity": ferocity,
                "bulk": bulk,
                "ear_size": ear_size,
                "horn_curve": horn_curve,
                "eye_size": eye_size,
            }

            v_i = v0.copy()
            wj_i = wj0.copy()

            # Bulk: broaden jaw/cheeks/cranium
            b_sc = 1.0 + (bulk - 0.5) * 0.28
            v_i[:, 0] *= b_sc
            wj_i[:, 0] *= b_sc
            # Keep eyeball strictly spherical!
            eb_c = wj_i[3]
            e_sc = 1.0 + (eye_size - 0.5) * 0.26
            v_i[eyeball_idx] = eb_c[None, :] + (v0[eyeball_idx] - wj0[3][None, :]) * e_sc

            # Ferocity: heavier brow + longer snout + stronger jaw + larger fangs
            f_off = (ferocity - 0.5)
            brow_w = np.clip(sw0[:, 6] + sw0[:, 7] + sw0[:, 8], 0.0, 1.0)
            snout_w = np.clip(sw0[:, 13] + sw0[:, 14], 0.0, 1.0)
            jaw_w = np.clip(sw0[:, 17] + sw0[:, 18] + sw0[:, 19], 0.0, 1.0)
            v_i[:, 2] += brow_w * (0.016 * f_off) + snout_w * (0.020 * f_off) + jaw_w * (0.014 * f_off)
            v_i[:, 1] -= brow_w * (0.008 * f_off)
            wj_i[[6, 7, 8], 2] += 0.016 * f_off
            wj_i[[13, 14], 2] += 0.020 * f_off
            wj_i[[17, 18, 19], 2] += 0.014 * f_off
            # Fang scaling
            for f_idx in (fang_l_idx, fang_r_idx):
                fc = v_i[f_idx].mean(axis=0)
                v_i[f_idx] = fc + (v_i[f_idx] - fc) * (1.0 + 0.35 * f_off)

            # Single right ear length & droop variation
            er_base = wj_i[9]
            er_sc = 1.0 + (ear_size - 0.5) * 0.55
            er_droop = (rng.uniform(-0.02, 0.02))
            v_i[ear_idx] = er_base + (v_i[ear_idx] - er_base) * np.array([er_sc, er_sc, 1.0], dtype=np.float32)
            v_i[ear_idx, 1] += part_indices["ear_r_s"] * er_droop
            wj_i[10] = er_base + (wj_i[10] - er_base) * np.array([er_sc, er_sc, 1.0], dtype=np.float32)
            wj_i[10, 1] += 0.6 * er_droop

            # Single left horn length & forward curl variation
            hn_base = wj_i[11]
            hn_sc = 1.0 + (horn_curve - 0.5) * 0.55
            hn_curl = (horn_curve - 0.5) * 0.035
            v_i[horn_idx] = hn_base + (v_i[horn_idx] - hn_base) * np.array([1.0, hn_sc, hn_sc], dtype=np.float32)
            v_i[horn_idx, 2] += (part_indices["horn_l_s"] ** 1.5) * hn_curl
            wj_i[12] = hn_base + (wj_i[12] - hn_base) * np.array([1.0, hn_sc, hn_sc], dtype=np.float32)
            wj_i[12, 2] += 0.55 * hn_curl

            # Keep eyeball clearance on eyelid rims
            r_eye_i = float(np.max(np.linalg.norm(v_i[eyeball_idx] - eb_c[None, :], axis=1)))
            lid_m = ((sw0[:, 4] + sw0[:, 5]) > 0.12)
            l_vecs = v_i[lid_m] - eb_c[None, :]
            l_d = np.linalg.norm(l_vecs, axis=1, keepdims=True)
            need = (l_d[:, 0] < r_eye_i + 0.0028) & (l_vecs[:, 2] > 0.0)
            if np.any(need):
                li = np.where(lid_m)[0][need]
                v_i[li] = eb_c[None, :] + (l_vecs[need] / np.maximum(l_d[need], 1e-6)) * (r_eye_i + 0.0028)

            loc_t_i = np.array(
                [wj_i[j] if p < 0 else (wj_i[j] - wj_i[p]) for j, p in enumerate(CYCLOPS_PARENTS)],
                dtype=np.float32,
            )
            skel_i = SkeletonSpec(
                joint_names=list(CYCLOPS_JOINT_NAMES),
                parent_indices=list(CYCLOPS_PARENTS),
                rest_local_translations=loc_t_i,
                rest_local_rotations_xyz=np.zeros((J, 3), dtype=np.float32),
                core_joint_indices=list(range(J)),
            )
            exprs = _synthesize_cyclops_expressions(
                v_i, skel_i, sw0, part_indices, scale_jitter=float(rng.uniform(0.92, 1.08))
            )

        samples.append(
            FaceSample(
                sample_id=f"cyclops_{i:03d}",
                neutral_vertices=v_i.astype(np.float32),
                world_joints=wj_i.astype(np.float32),
                expressions=exprs,
                skin_weights=sw0.copy(),
                semantic_attributes=sem,
            )
        )

    return FaceDataset(archetype=archetype, samples=samples)


def train_arkit_to_cyclops_retargeter(
    arkit_curve_names: List[str],
    seed: int = 42,
) -> CurveRetargeter:
    """Train a cross-species CurveRetargeter: Human ARKit 52 -> Cyclops 16 OpenRigLogic curves.

    Demonstrates driving a 1-eye, 1-ear monster directly from standard human facial mocap curves!
    """
    rng = np.random.default_rng(seed)
    n_src = len(arkit_curve_names)
    n_tgt = len(CYCLOPS_GUI_CURVES)
    src_idx = {n: i for i, n in enumerate(arkit_curve_names)}

    def get_col(x: np.ndarray, names: List[str]) -> np.ndarray:
        cols = [x[:, src_idx[n]] for n in names if n in src_idx]
        if not cols:
            return np.zeros(x.shape[0], dtype=np.float32)
        return np.mean(np.stack(cols, axis=1), axis=1)

    # Generate 1,200 paired mocap frames (sparse singles + realistic combos)
    N = 1200
    X = np.zeros((N, n_src), dtype=np.float32)
    for r in range(N):
        k = int(rng.integers(1, 5))
        cols = rng.choice(n_src, size=min(k, n_src), replace=False)
        X[r, cols] = rng.uniform(0.1, 1.0, size=len(cols)).astype(np.float32)

    Y = np.zeros((N, n_tgt), dtype=np.float32)
    # Semantic cross-species mapping:
    # 2 human eyes -> 1 central cyclops eye!
    Y[:, 0] = np.clip(get_col(X, ["CTRL_eyeBlinkLeft", "CTRL_eyeBlinkRight", "eyeBlinkLeft", "eyeBlinkRight"]), 0.0, 1.0)
    Y[:, 1] = np.clip(get_col(X, ["CTRL_eyeWideLeft", "CTRL_eyeWideRight", "eyeWideLeft", "eyeWideRight"]), 0.0, 1.0)
    Y[:, 2] = np.clip(get_col(X, ["CTRL_eyeLookUpLeft", "CTRL_eyeLookUpRight", "eyeLookUpLeft", "eyeLookUpRight"]), 0.0, 1.0)
    Y[:, 3] = np.clip(get_col(X, ["CTRL_eyeLookDownLeft", "CTRL_eyeLookDownRight", "eyeLookDownLeft", "eyeLookDownRight"]), 0.0, 1.0)
    Y[:, 4] = np.clip(get_col(X, ["CTRL_eyeLookOutLeft", "CTRL_eyeLookInRight", "eyeLookOutLeft", "eyeLookInRight"]), 0.0, 1.0)
    Y[:, 5] = np.clip(get_col(X, ["CTRL_eyeLookInLeft", "CTRL_eyeLookOutRight", "eyeLookInLeft", "eyeLookOutRight"]), 0.0, 1.0)
    # Brows
    Y[:, 6] = np.clip(get_col(X, ["CTRL_browDownLeft", "CTRL_browDownRight", "browDownLeft", "browDownRight"]), 0.0, 1.0)
    Y[:, 7] = np.clip(get_col(X, ["CTRL_browInnerUp", "CTRL_browOuterUpLeft", "CTRL_browOuterUpRight", "browInnerUp"]), 0.0, 1.0)
    Y[:, 8] = np.clip(get_col(X, ["CTRL_eyeSquintLeft", "CTRL_eyeSquintRight", "eyeSquintLeft", "eyeSquintRight"]), 0.0, 1.0)
    # Single right ear responds expressively to human surprise/brow-up & anger!
    Y[:, 9] = np.clip(get_col(X, ["CTRL_browOuterUpRight", "browOuterUpRight"]) * 0.9, 0.0, 1.0)
    Y[:, 10] = np.clip(get_col(X, ["CTRL_browDownLeft", "CTRL_browDownRight", "browDownLeft", "browDownRight"]) * 0.85, 0.0, 1.0)
    Y[:, 11] = np.clip(get_col(X, ["CTRL_browInnerUp", "CTRL_eyeWideLeft", "browInnerUp"]) * 0.85, 0.0, 1.0)
    # Jaw, snarl, grin, cheek puff
    Y[:, 12] = np.clip(get_col(X, ["CTRL_jawOpen", "jawOpen"]), 0.0, 1.0)
    Y[:, 13] = np.clip(get_col(X, ["CTRL_noseSneerLeft", "CTRL_noseSneerRight", "noseSneerLeft", "noseSneerRight"]), 0.0, 1.0)
    Y[:, 14] = np.clip(get_col(X, ["CTRL_mouthSmileLeft", "CTRL_mouthSmileRight", "mouthSmileLeft", "mouthSmileRight"]), 0.0, 1.0)
    Y[:, 15] = np.clip(get_col(X, ["CTRL_cheekPuff", "cheekPuff"]), 0.0, 1.0)

    retargeter = CurveRetargeter(
        source_curve_names=list(arkit_curve_names),
        target_curve_names=list(CYCLOPS_GUI_CURVES),
        target_min=np.zeros(n_tgt, dtype=np.float32),
        target_max=np.ones(n_tgt, dtype=np.float32),
        hidden_dim=64,
    )
    retargeter.fit_pairs(X, Y, epochs=350, lr=1e-2)
    return retargeter
