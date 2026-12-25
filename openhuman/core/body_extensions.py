"""Humanoit-aligned Body Extensions (100% topology- & skeleton-agnostic).

Integrates key body extensions from Humanoit onto any OpenHumanStudio BodyModel:
1. Dynamic height-scaled measurement slider bounds (`variableInputRange` + automatic global PCA sweep fallback + unlock multiplier)
2. Topology-agnostic post-fit Proportions (8 joint+skin continuous warps) & Breasts/Glutes anatomical sculpting (6 L/R controls with tanh safety clamping)
3. AIST anthropometric survey taut-tape convex-hull girths & proportions
4. 3-way circular preset blend weights (`blend_weights_circle`) + CSV measurement report generator
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import csv
import io
import math
import numpy as np


# Humanoit form-v1 metric contours in meters. Chest is the UI alias for Bust.
# Format: name -> (min_at_short_H, min_at_tall_H, max_at_short_H, max_at_tall_H)
UE59_VARIABLE_RANGES_M: Dict[str, Tuple[float, float, float, float]] = {
    "Height":                 (1.35, 1.35, 2.20, 2.20),
    "Bust":                   (0.75, 0.91, 1.22, 1.60),
    "Chest":                  (0.75, 0.91, 1.22, 1.60),
    "Bust Span":              (0.14, 0.21, 0.25, 0.36),
    "Underbust":              (0.62, 0.82, 1.10, 1.65),
    "Waist":                  (0.55, 0.70, 1.25, 1.60),
    "Rise":                   (0.58, 0.58, 1.40, 1.40),
    "Inseam":                 (0.48, 0.90, 0.54, 1.10),
    "Hip":                    (0.76, 1.04, 1.30, 1.65),
    "High Hip":               (0.66, 0.82, 1.30, 1.65),
    "Neck Base":              (0.33, 0.33, 0.50, 0.65),
    "Neck":                   (0.31, 0.31, 0.45, 0.56),
    "Thigh":                  (0.39, 0.51, 0.60, 1.05),
    "Knee":                   (0.26, 0.36, 0.40, 0.57),
    "Calf":                   (0.26, 0.34, 0.42, 0.60),
    "Front Interscye Length": (0.27, 0.33, 0.46, 0.55),
    "Upper Arm Length":       (0.25, 0.38, 0.30, 0.54),
    "Lower Arm Length":       (0.18, 0.22, 0.23, 0.35),
    "Bicep":                  (0.20, 0.26, 0.41, 0.63),
    "Elbow":                  (0.16, 0.19, 0.32, 0.48),
    "Wrist":                  (0.11, 0.13, 0.20, 0.32),
    "Neck to Waist":          (0.27, 0.27, 0.38, 0.53),
    "Across Shoulder":        (0.22, 0.30, 0.40, 0.54),
    "Shoulder Height":        (1.12, 1.12, 1.92, 1.92),
    "Shoulder to Apex":       (0.19, 0.21, 0.30, 0.44),
    "Neck Length":            (0.04, 0.08, 0.08, 0.18),
    "Forearm":                (0.14, 0.25, 0.32, 0.50),
    "Hand Circumference":     (0.12, 0.25, 0.18, 0.32),
}


@dataclass
class BodySculptExtensions:
    """Post-fit topology-agnostic body proportion & anatomical sculpt controls (mirrors Humanoit Proportions/Breasts/Glutes)."""

    # Proportions (-1..+1 -> percentage warp around neutral 0.0)
    head_scale: float = 0.0
    neck_length: float = 0.0
    shoulder_width: float = 0.0
    torso_length: float = 0.0
    arm_length: float = 0.0
    leg_length: float = 0.0
    hand_scale: float = 0.0
    foot_scale: float = 0.0
    rib_span: float = 0.0
    rib_depth: float = 0.0
    waist_span: float = 0.0
    waist_depth: float = 0.0
    hip_span: float = 0.0
    hip_depth: float = 0.0
    head_width: float = 0.0
    neck_width: float = 0.0
    upperarm_width: float = 0.0
    forearm_width: float = 0.0
    thigh_width: float = 0.0
    thigh_depth: float = 0.0
    knee_width: float = 0.0
    calf_width: float = 0.0
    shin_depth: float = 0.0
    ankle_width: float = 0.0
    foot_width: float = 0.0
    foot_length: float = 0.0
    shoulder_height: float = 0.0
    knee_height: float = 0.0
    pelvis_height: float = 0.0
    head_forward: float = 0.0
    rib_forward: float = 0.0
    waist_forward: float = 0.0
    hip_forward: float = 0.0
    knee_forward: float = 0.0
    ankle_forward: float = 0.0

    # Breasts & Glutes (-1..+1; L/R pairs support independent or mirrored editing!)
    breast_size_l: float = 0.0
    breast_size_r: float = 0.0
    breast_lift_l: float = 0.0
    breast_lift_r: float = 0.0
    breast_separation: float = 0.0
    breast_fullness_l: float = 0.0
    breast_fullness_r: float = 0.0
    glute_fullness_l: float = 0.0
    glute_fullness_r: float = 0.0
    glute_lift_l: float = 0.0
    glute_lift_r: float = 0.0

    def is_identity(self) -> bool:
        return all(abs(float(v)) < 1e-5 for v in self.to_dict().values())

    def to_dict(self) -> Dict[str, float]:
        return {key: float(value) for key, value in vars(self).items()}

    def update(self, values: Dict[str, float]) -> None:
        for k, v in values.items():
            if hasattr(self, k):
                setattr(self, k, float(np.clip(float(v), -1.5, 1.5)))

    def clone(self) -> "BodySculptExtensions":
        return BodySculptExtensions(**self.to_dict())


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _find_joint(joint_names: List[str], candidates: List[str]) -> Optional[int]:
    lmap = {n.lower(): i for i, n in enumerate(joint_names)}
    for c in candidates:
        if c.lower() in lmap:
            return lmap[c.lower()]
    for c in candidates:
        cl = c.lower()
        for n, i in lmap.items():
            if cl in n and not n.startswith("bd_") and "twist" not in n:
                return i
    return None


def apply_body_sculpt_extensions(
    vertices: np.ndarray,
    world_joints: np.ndarray,
    joint_names: List[str],
    ext: BodySculptExtensions,
    surface_joint_vertex_map: Optional[Dict[int, int]] = None,
    up_axis: int = 1,
    parent_indices=None,
    skin_weights=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply smooth topology-agnostic bind-space proportions & breast/glute sculpt to BOTH mesh and joints.

    Mirrors Humanoit `src/epic/proportions.js`, `src/epic/breasts.js`, `src/epic/glutes.js`:
    - Continuous C1 smoothstep fields keyed to anatomical joint frames (works on ANY rig/topology!)
    - Soft tanh guards prevent rib-cage caving or midline self-intersection
    - Re-grounds feet at Y=0 and re-snaps all `surface_joint_vertex_map` bones to exact 0.00 mm!
    """
    if ext is None or ext.is_identity():
        return vertices, world_joints

    v = vertices.astype(np.float32, copy=True)
    j = world_joints.astype(np.float32, copy=True)

    y_min = float(v[:, up_axis].min())
    y_max = float(v[:, up_axis].max())
    H = max(y_max - y_min, 0.5)

    def _jp(cands: List[str], fallback: np.ndarray) -> np.ndarray:
        idx = _find_joint(joint_names, cands)
        return j[idx].copy() if idx is not None else fallback.astype(np.float32)

    p_pelvis = _jp(["root", "pelvis", "hips"], np.array([0.0, y_min + 0.53 * H, 0.0]))
    p_spine2 = _jp(["c_spine2", "spine_04", "spine2", "spine01"], np.array([0.0, y_min + 0.72 * H, 0.0]))
    p_neck = _jp(["c_neck", "neck_01", "neck01", "neck"], np.array([0.0, y_min + 0.83 * H, 0.0]))
    p_head = _jp(["c_head", "head"], np.array([0.0, y_min + 0.88 * H, 0.0]))
    p_sh_l = _jp(["l_uparm", "upperarm_l", "upperarm01.L"], np.array([+0.19, y_min + 0.81 * H, 0.0]))
    p_sh_r = _jp(["r_uparm", "upperarm_r", "upperarm01.R"], np.array([-0.19, y_min + 0.81 * H, 0.0]))
    p_wr_l = _jp(["l_wrist", "hand_l", "wrist.L"], np.array([+0.62, y_min + 0.54 * H, 0.0]))
    p_wr_r = _jp(["r_wrist", "hand_r", "wrist.R"], np.array([-0.62, y_min + 0.54 * H, 0.0]))
    p_hip_l = _jp(["l_upleg", "thigh_l", "upperleg01.L"], np.array([+0.095, y_min + 0.52 * H, 0.0]))
    p_hip_r = _jp(["r_upleg", "thigh_r", "upperleg01.R"], np.array([-0.095, y_min + 0.52 * H, 0.0]))
    p_foot_l = _jp(["l_foot", "foot_l", "foot.L"], np.array([+0.095, y_min + 0.05 * H, 0.0]))
    p_foot_r = _jp(["r_foot", "foot_r", "foot.R"], np.array([-0.095, y_min + 0.05 * H, 0.0]))

    # Pack [verts; joints] so both deform identically through every smooth proportion field!
    V = len(v)
    original = np.concatenate([v, j], axis=0)
    pts = original.copy()

    # A hanging arm and the flank can have the same projection onto the arm axis.
    # Use the calibrated skin of the entire arm chain to keep those surfaces separate.
    arm = None
    roots = [_find_joint(joint_names, names) for names in (
        ["l_uparm", "upperarm_l", "upperarm01.L"], ["r_uparm", "upperarm_r", "upperarm01.R"])]
    if parent_indices is not None and skin_weights is not None and None not in roots:
        chain = np.zeros(len(j), dtype=np.float32)
        for i, parent in enumerate(parent_indices):
            chain[i] = 1. if i in roots else chain[parent] if parent >= 0 else 0.
        if np.any(chain):
            arm = np.concatenate([skin_weights[:, chain > 0].sum(axis=1), chain]).clip(0., 1.)

    x, y, z = original.T
    # Sample all envelopes in the same fitted frame, independent of slider order.
    for center, span, depth, forward in (
        (p_spine2, ext.rib_span, ext.rib_depth, ext.rib_forward),
        ((p_pelvis+p_spine2)*.5, ext.waist_span, ext.waist_depth, ext.waist_forward),
        (p_pelvis, ext.hip_span, ext.hip_depth, ext.hip_forward),
    ):
        if span or depth or forward:
            w = 1. - _smoothstep(0., .115*H, np.abs(y-center[1]))
            w *= 1. - _smoothstep(.105*H, .175*H, np.abs(x))
            if arm is not None:
                w *= 1. - arm
            pts[:, 0] += w * x * (.14*span)
            pts[:, 2] += w * ((z-center[2]) * (.16*depth) + .02*H*forward)

    if ext.head_width or ext.neck_width or ext.head_forward:
        skull = _smoothstep(p_neck[1], p_head[1], y)
        neck = _smoothstep(p_sh_l[1], p_neck[1], y) * (1. - skull)
        pts[:, 0] += .16 * x * (skull*ext.head_width + neck*ext.neck_width)
        pts[:, 2] += .02 * H * skull * ext.head_forward
    if ext.shoulder_height:
        w = _smoothstep(p_spine2[1]-.05*H, p_sh_l[1], y)
        w *= _smoothstep(0., abs(float(p_sh_l[0])), np.abs(x))
        w *= 1. - _smoothstep(p_sh_l[1], p_neck[1], y)
        if arm is not None:
            w += (1. - w)*arm
        pts[:, 1] += .023 * H * ext.shoulder_height * w
    if ext.upperarm_width or ext.forearm_width:
        for side, shoulder, wrist, names in (
            (1., p_sh_l, p_wr_l, ["l_loarm", "lowerarm_l", "lowerarm01.L"]),
            (-1., p_sh_r, p_wr_r, ["r_loarm", "lowerarm_r", "lowerarm01.R"]),
        ):
            elbow = _jp(names, (shoulder+wrist)*.5)
            influence = arm if arm is not None else _smoothstep(.1*H, .16*H, np.abs(x))
            for start, end, width in ((shoulder, elbow, ext.upperarm_width), (elbow, wrist, ext.forearm_width)):
                axis = end-start
                t = ((original-start) @ axis) / max(float(axis @ axis), 1.e-8)
                w = _smoothstep(-.05, .32, t) * (1. - _smoothstep(.65, 1.05, t))
                radial = original-start-t[:, None]*axis
                pts += (.25*width*w*influence*(side*x > 0.))[:, None]*radial

    if any((ext.thigh_width, ext.knee_width, ext.calf_width, ext.ankle_width, ext.thigh_depth, ext.shin_depth,
            ext.foot_width, ext.foot_length, ext.knee_height, ext.pelvis_height, ext.knee_forward, ext.ankle_forward)):
        for side, hip, foot, names in (
            (1., p_hip_l, p_foot_l, ["l_leg", "calf_l", "lowerleg01.L"]),
            (-1., p_hip_r, p_foot_r, ["r_leg", "calf_r", "lowerleg01.R"]),
        ):
            knee = _jp(names, (hip+foot)*.5)
            upper = _smoothstep(knee[1], hip[1], y)
            lower = _smoothstep(foot[1], knee[1], y)
            axis = foot + lower[:, None]*(knee-foot) + upper[:, None]*(hip-knee)
            weight = _smoothstep(-.025*H, .025*H, side*x) * (1.-_smoothstep(hip[1], hip[1]+.10*H, y))
            if arm is not None:
                weight *= 1.-arm
            mid = lower*(1.-upper)
            thigh, calf = 4.*upper*(1.-upper), 4.*lower*(1.-lower)
            ankle = 1.-_smoothstep(foot[1], foot[1]+.10*H, y)
            sole = 1.-_smoothstep(foot[1]-.018*H, foot[1]+.022*H, y)
            width = (ext.thigh_width*thigh + ext.calf_width*calf + ext.knee_width*mid**4
                     + ext.ankle_width*(ankle-sole) + ext.foot_width*sole)
            depth = ext.thigh_depth*thigh + ext.shin_depth*calf + ext.foot_length*sole
            pts[:, 0] += .18*weight*width*(x-axis[:, 0])*_smoothstep(0., .04*H, np.abs(x))
            pts[:, 1] += .028*H*weight*(mid*ext.knee_height + upper*ext.pelvis_height)
            pts[:, 2] += weight*(.18*depth*(z-axis[:, 2]) + .018*H*(mid*ext.knee_forward + (1.-lower)*ext.ankle_forward))

    # 1) Leg Length: stretch vertically between ankle and hip socket, translating upper body smoothly
    if abs(ext.leg_length) > 1e-5:
        d_leg = float(np.tanh(ext.leg_length * 0.85)) * 0.10 * H
        y_ank = 0.5 * (p_foot_l[1] + p_foot_r[1])
        y_hip = 0.5 * (p_hip_l[1] + p_hip_r[1])
        w = _smoothstep(y_ank, y_hip, pts[:, 1])
        pts[:, 1] += w * d_leg

    # 2) Torso Length: stretch vertically between pelvis and neck
    if abs(ext.torso_length) > 1e-5:
        d_tor = float(np.tanh(ext.torso_length * 0.85)) * 0.075 * H
        w = _smoothstep(p_pelvis[1] + 0.02, p_neck[1] - 0.02, pts[:, 1])
        pts[:, 1] += w * d_tor

    # 3) Neck Length: stretch vertically between neck base and head pivot
    if abs(ext.neck_length) > 1e-5:
        d_nk = float(np.tanh(ext.neck_length * 0.85)) * 0.032 * H
        w = _smoothstep(p_neck[1] - 0.025, p_head[1] - 0.01, pts[:, 1])
        pts[:, 1] += w * d_nk

    # 4) Head Scale: 3D uniform scale around head-neck pivot above neck
    if abs(ext.head_scale) > 1e-5:
        s_h = 1.0 + float(np.tanh(ext.head_scale * 0.85)) * 0.22
        piv = pts[V + (_find_joint(joint_names, ["c_neck", "neck_01", "neck01", "neck"]) or 0)].copy() if len(joint_names) else p_neck
        w = _smoothstep(piv[1] + 0.005, piv[1] + 0.075, pts[:, 1])
        pts += (w[:, None] * (s_h - 1.0)) * (pts - piv[None, :])

    # 5) Shoulder Width: lateral smoothstep outward from spine above waist (carrying arms rigidly!)
    if abs(ext.shoulder_width) > 1e-5:
        d_sh = float(np.tanh(ext.shoulder_width * 0.85)) * 0.048 * H
        w_y = _smoothstep(p_pelvis[1] + 0.06 * H, p_sh_l[1] - 0.02 * H, pts[:, 1]) * (
            1.0 - _smoothstep(p_neck[1] + 0.02 * H, p_head[1] + 0.01 * H, pts[:, 1])
        )
        w_x = _smoothstep(0.035, abs(float(p_sh_l[0])) + 0.02, np.abs(pts[:, 0]))
        weight = w_y * w_x
        if arm is not None:
            weight += arm * (1. - weight)
        pts[:, 0] += np.sign(pts[:, 0]) * weight * d_sh

    # 6) Arm Length: stretch along each arm axis from shoulder to wrist (rigidly carrying hand!)
    if abs(ext.arm_length) > 1e-5:
        f_arm = float(np.tanh(ext.arm_length * 0.85)) * 0.14
        for sgn, p_sh, p_wr in [(+1.0, p_sh_l, p_wr_l), (-1.0, p_sh_r, p_wr_r)]:
            axis = p_wr - p_sh
            alen = max(float(np.linalg.norm(axis)), 0.1)
            u = axis / alen
            rel = original - p_sh
            proj = rel @ u
            if arm is None:
                perp = np.linalg.norm(rel - proj[:, None] * u, axis=1)
                side_m = _smoothstep(.7, 1.25, rel[:, 0]*sgn/abs(float(p_sh[0]) or .1) + 1.)
                side_m *= 1. - _smoothstep(.08*H, .15*H, perp)
            else:
                side_m = arm * (pts[:, 0] * sgn > 0.)
            w = _smoothstep(0.02, alen, proj) * side_m
            pts += (w[:, None] * (f_arm * alen)) * u[None, :]

    # 7) Hand Scale: 3D uniform scale distal to each wrist
    if abs(ext.hand_scale) > 1e-5:
        s_ha = 1.0 + float(np.tanh(ext.hand_scale * 0.85)) * 0.25
        for sgn, p_sh, p_wr in [(+1.0, p_sh_l, p_wr_l), (-1.0, p_sh_r, p_wr_r)]:
            u = p_wr - p_sh
            u /= max(float(np.linalg.norm(u)), 1e-5)
            rel = original - p_wr
            proj = rel @ u
            w = _smoothstep(-.014*H, .015*H, proj) * (x*sgn > 0.)
            if arm is not None:
                w *= arm
            else:
                perp = np.linalg.norm(rel-proj[:, None]*u, axis=1)
                w *= 1. - _smoothstep(.085*H, .15*H, perp)
            pts += (w[:, None] * (s_ha - 1.0)) * rel

    # 8) Foot Scale: 3D uniform scale around each ankle below ankle+0.02m
    if abs(ext.foot_scale) > 1e-5:
        s_ft = 1.0 + float(np.tanh(ext.foot_scale * 0.85)) * 0.22
        for sgn, p_ft in [(+1.0, p_foot_l), (-1.0, p_foot_r)]:
            w = (1.0 - _smoothstep(p_ft[1] - 0.01, p_ft[1] + 0.045, pts[:, 1])) * (pts[:, 0] * sgn > 0.0).astype(np.float32)
            pts += (w[:, None] * (s_ft - 1.0)) * (pts - p_ft[None, :])

    # 9) Breasts Sculpting (L/R independent or symmetric, smoothstep radial field with midline/ribcage guards!)
    # Anchored to `bd_spine_04_breast_l/r` if present, else anatomical chest-anterior location
    has_breast = any(
        abs(val) > 1e-5
        for val in (
            ext.breast_size_l, ext.breast_size_r, ext.breast_lift_l, ext.breast_lift_r,
            ext.breast_separation, ext.breast_fullness_l, ext.breast_fullness_r,
        )
    )
    if has_breast:
        p_bl = _jp(["bd_spine_04_breast_l"], np.array([+0.095, p_spine2[1] + 0.015, p_spine2[2] + 0.13]))
        p_br = _jp(["bd_spine_04_breast_r"], np.array([-0.095, p_spine2[1] + 0.015, p_spine2[2] + 0.13]))
        rad_b = 0.095 * (H / 1.72)
        for sgn, ctr, sz, lft, full in [
            (+1.0, p_bl, ext.breast_size_l, ext.breast_lift_l, ext.breast_fullness_l),
            (-1.0, p_br, ext.breast_size_r, ext.breast_lift_r, ext.breast_fullness_r),
        ]:
            # Only anterior chest vertices on this side (protect back & arms!)
            dx = pts[:, 0] - ctr[0]
            dy = pts[:, 1] - ctr[1]
            dz = pts[:, 2] - ctr[2]
            r_xy = np.sqrt((dx / (1.05 * rad_b)) ** 2 + (dy / (0.95 * rad_b)) ** 2)
            # Front torso mask: z > spine_z + 0.02 and lateral within torso (|x| < |shoulder_x| * 0.92)
            front_m = _smoothstep(p_spine2[2] + 0.01, ctr[2] - 0.02, pts[:, 2]) * (
                1.0 - _smoothstep(abs(float(p_sh_l[0])) * 0.85, abs(float(p_sh_l[0])) * 1.05, np.abs(pts[:, 0]))
            )
            # Midline cleft guard so L & R never fold across x = 0!
            mid_guard = _smoothstep(0.008, 0.032, pts[:, 0] * sgn)
            w = np.exp(-1.65 * r_xy * r_xy) * front_m * mid_guard
            w_broad = np.exp(-0.95 * r_xy * r_xy) * front_m * mid_guard

            if abs(sz) > 1e-5:
                s_val = float(np.tanh(sz * 0.85))
                # Forward projection + subtle natural gravity droop + radial expansion
                pts[:, 2] += w * (s_val * 0.048 * (H / 1.72))
                pts[:, 1] -= w * (max(s_val, 0.0) * 0.012 * (H / 1.72))
                pts[:, 0] += w * (dx / max(rad_b, 1e-4)) * (s_val * 0.014 * (H / 1.72))
            if abs(full) > 1e-5:
                f_val = float(np.tanh(full * 0.85))
                # Upper/outer slope fullness
                pts[:, 2] += w_broad * (f_val * 0.026 * (H / 1.72))
                pts[:, 1] += w_broad * (dy / max(rad_b, 1e-4)) * (f_val * 0.012 * (H / 1.72))
            if abs(lft) > 1e-5:
                l_val = float(np.tanh(lft * 0.85))
                pts[:, 1] += w * (l_val * 0.032 * (H / 1.72))
                pts[:, 2] += w * (l_val * 0.008 * (H / 1.72))
            if abs(ext.breast_separation) > 1e-5:
                sep_val = float(np.tanh(ext.breast_separation * 0.85))
                pts[:, 0] += w * sgn * (sep_val * 0.024 * (H / 1.72))

    # 10) Glutes Sculpting (L/R posterior pelvis smoothstep lobes, zero midline crossing!)
    has_glute = any(abs(val) > 1e-5 for val in (ext.glute_fullness_l, ext.glute_fullness_r, ext.glute_lift_l, ext.glute_lift_r))
    if has_glute:
        rad_g = 0.115 * (H / 1.72)
        for sgn, p_hp, full, lft in [
            (+1.0, p_hip_l, ext.glute_fullness_l, ext.glute_lift_l),
            (-1.0, p_hip_r, ext.glute_fullness_r, ext.glute_lift_r),
        ]:
            ctr_g = np.array([sgn * 0.095 * (H / 1.72), p_hp[1] - 0.015 * H, p_hp[2] - 0.11 * (H / 1.72)], dtype=np.float32)
            dx = pts[:, 0] - ctr_g[0]
            dy = pts[:, 1] - ctr_g[1]
            r_xy = np.sqrt((dx / (1.05 * rad_g)) ** 2 + (dy / (1.05 * rad_g)) ** 2)
            back_m = 1.0 - _smoothstep(p_hp[2] - 0.04, p_hp[2] + 0.02, pts[:, 2])
            mid_g = _smoothstep(0.006, 0.028, pts[:, 0] * sgn)
            w = np.exp(-1.45 * r_xy * r_xy) * back_m * mid_g
            if abs(full) > 1e-5:
                gf = float(np.tanh(full * 0.85))
                pts[:, 2] -= w * (gf * 0.048 * (H / 1.72))  # posterior (-Z) projection
                pts[:, 0] += w * sgn * (gf * 0.014 * (H / 1.72))  # subtle outer hip curve
            if abs(lft) > 1e-5:
                gl = float(np.tanh(lft * 0.85))
                pts[:, 1] += w * (gl * 0.032 * (H / 1.72))

    v_out = pts[:V]
    j_out = pts[V:]

    # Re-ground feet cleanly at Y = 0 and re-snap all UE 5.9 surface `bd_*` bones to 0.00 mm!
    floor_shift = float(v_out[:, up_axis].min())
    v_out[:, up_axis] -= floor_shift
    j_out[:, up_axis] -= floor_shift
    if surface_joint_vertex_map:
        for ji, vi in surface_joint_vertex_map.items():
            if 0 <= ji < len(j_out) and 0 <= vi < len(v_out):
                j_out[ji] = v_out[vi]

    return v_out.astype(np.float32), j_out.astype(np.float32)


def compute_variable_measurement_ranges(
    measurement_specs: List[object],
    current_height_m: float,
    neutral_measurements: Dict[str, float],
    scale_by_height: bool = True,
    unlock: bool = False,
    unlock_multiplier: float = 2.5,
    uniform_scale: float = 1.0,
    scale_measurement: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Interpolate metric bounds in unscaled meters as in Humanoit ranges.js."""
    short, _, _, tall = UE59_VARIABLE_RANGES_M["Height"]
    t_h = float(np.clip((current_height_m / uniform_scale - short) / (tall - short), 0.0, 1.0))
    out: Dict[str, Dict[str, float]] = {}
    for m in measurement_specs:
        nm = m.name
        kind = m.kind.lower()
        base_v = float(neutral_measurements.get(nm, 1.0))
        if kind == "semantic":
            lo = float(m.min_value) if m.min_value is not None else 0.0
            hi = float(m.max_value) if m.max_value is not None else 1.0
            src = "semantic"
        elif scale_measurement and m.min_value is not None and m.max_value is not None:
            factor = 1.0
            if scale_by_height and nm != scale_measurement:
                factor = current_height_m / neutral_measurements[scale_measurement]
            lo, hi = float(m.min_value) * factor, float(m.max_value) * factor
            src = "calibrated"
        elif nm in UE59_VARIABLE_RANGES_M:
            lo_s, lo_t, hi_s, hi_t = UE59_VARIABLE_RANGES_M[nm]
            lo = uniform_scale * (lo_s + (lo_t - lo_s) * t_h if scale_by_height else lo_s)
            hi = uniform_scale * (hi_s + (hi_t - hi_s) * t_h if scale_by_height else hi_t)
            src = "ue59_variable"
        elif m.min_value is not None and m.max_value is not None:
            lo, hi = float(m.min_value), float(m.max_value)
            src = "spec_fixed"
        else:
            # Automatic fallback for custom/private measurements: ±35% scaled by height ratio
            h_sc = (current_height_m / 1.72) if scale_by_height else 1.0
            lo = max(0.02, base_v * 0.65 * h_sc)
            hi = base_v * 1.42 * h_sc
            src = "auto_proportional"

        if unlock and kind != "semantic":
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * float(np.clip(unlock_multiplier, 1.0, 5.0))
            lo = mid - half
            hi = mid + half

        out[nm] = {
            "min": round(float(lo), 4),
            "max": round(float(hi), 4),
            "source": src,
        }
    return out


def blend_weights_circle(x: float, y: float) -> Tuple[float, float, float]:
    """Humanoit 3-donor 120° circular blend pad (`src/epic/body-extras.js → blendWeights`).

    Donors sit at angles:
      - Donor 0 (Top):         (0, -1)
      - Donor 1 (Bottom-Left): (-sqrt(3)/2, +0.5)
      - Donor 2 (Bottom-Right):(+sqrt(3)/2, +0.5)
    Returns `(w0, w1, w2)` with `sum <= 1.0` (remainder `1 - sum` = current neutral/base!).
    """
    r = math.hypot(x, y)
    if r <= 0.008:
        return (0.0, 0.0, 0.0)
    r_c = min(1.0, r)
    # Angle measured clockwise from Top (0, -1) in [0, 2*pi)
    # Top = 0 deg, Bottom-Right = 120 deg, Bottom-Left = 240 deg
    ang = (math.atan2(x, -y) + 2.0 * math.pi) % (2.0 * math.pi)
    sector_rad = 2.0 * math.pi / 3.0
    # Map sectors cleanly to (0=Top, 1=Bottom-Right, 2=Bottom-Left)
    sec = int(ang // sector_rad) % 3
    t = (ang - sec * sector_rad) / sector_rad
    w = [0.0, 0.0, 0.0]
    w[sec] = r_c * (1.0 - t)
    w[(sec + 1) % 3] = r_c * t
    return (float(w[0]), float(w[1]), float(w[2]))


def _convex_hull_perimeter_2d(pts: np.ndarray) -> float:
    """Andrew's monotone chain 2D convex hull perimeter (for AIST taut-tape girths)."""
    if len(pts) < 3:
        return 0.0
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper: List[np.ndarray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        return 0.0
    closed = np.vstack([hull, hull[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def compute_aist_survey_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    world_joints: np.ndarray,
    joint_names: List[str],
) -> Dict[str, float]:
    """Topology-agnostic AIST anthropometric survey readout (taut-tape convex hull girths & proportions, mm/ratios).

    Mirrors Humanoit `src/survey/slices.js` & `src/survey/index.js`.
    """
    v = vertices.astype(np.float64)
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    H = max(y1 - y0, 0.5)

    def _slice_hull_girth(y_level: float, max_x: float = 0.30) -> Tuple[float, float, float]:
        """Exact triangle-plane edge intersections -> (taut_girth_m, width_x_m, depth_z_m)."""
        y_vals = v[:, 1] - y_level
        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        y0s, y1s, y2s = y_vals[f0], y_vals[f1], y_vals[f2]
        # Keep triangles that straddle y_level
        has_pos = (y0s >= 0) | (y1s >= 0) | (y2s >= 0)
        has_neg = (y0s < 0) | (y1s < 0) | (y2s < 0)
        hit = np.where(has_pos & has_neg)[0]
        if len(hit) == 0:
            return 0.0, 0.0, 0.0
        pts_list = []
        for fi in hit:
            tri = faces[fi]
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                ya, yb = y_vals[a], y_vals[b]
                if (ya >= 0.0) != (yb >= 0.0):
                    t = ya / (ya - yb)
                    pt = v[a] + t * (v[b] - v[a])
                    if abs(pt[0]) <= max_x:
                        pts_list.append([pt[0], pt[2]])
        if len(pts_list) < 6:
            return 0.0, 0.0, 0.0
        pts2 = np.asarray(pts_list, dtype=np.float64)
        girth = _convex_hull_perimeter_2d(pts2)
        wx = float(pts2[:, 0].max() - pts2[:, 0].min())
        dz = float(pts2[:, 1].max() - pts2[:, 1].min())
        return girth, wx, dz

    chest_g, chest_w, chest_d = _slice_hull_girth(y0 + 0.718 * H, max_x=0.25)
    waist_g, waist_w, waist_d = _slice_hull_girth(y0 + 0.640 * H, max_x=0.25)
    hip_g, hip_w, hip_d = _slice_hull_girth(y0 + 0.495 * H, max_x=0.28)

    head_idx = _find_joint(joint_names, ["c_head", "head"])
    neck_idx = _find_joint(joint_names, ["c_neck", "neck_01", "neck01", "neck"])
    sh_l = _find_joint(joint_names, ["l_uparm", "upperarm_l", "upperarm01.L"])
    sh_r = _find_joint(joint_names, ["r_uparm", "upperarm_r", "upperarm01.R"])
    hip_l = _find_joint(joint_names, ["l_upleg", "thigh_l", "upperleg01.L"])
    knee_l = _find_joint(joint_names, ["l_lowleg", "calf_l"])

    head_h = float(y1 - (world_joints[neck_idx, 1] + 0.03)) if neck_idx is not None else 0.23
    acromial_b = float(np.linalg.norm(world_joints[sh_l] - world_joints[sh_r])) if (sh_l is not None and sh_r is not None) else chest_w
    trochanter_h = float(world_joints[hip_l, 1] - y0) if hip_l is not None else 0.52 * H
    knee_h = float(world_joints[knee_l, 1] - y0) if knee_l is not None else 0.28 * H

    return {
        "Stature_mm": round(H * 1000.0, 1),
        "Heads_Tall": round(H / max(head_h, 0.14), 2),
        "WHR_Waist_Hip": round(waist_g / max(hip_g, 1e-4), 3),
        "Chest_Taut_mm": round(chest_g * 1000.0, 1),
        "Waist_Taut_mm": round(waist_g * 1000.0, 1),
        "Hip_Taut_mm": round(hip_g * 1000.0, 1),
        "Waist_Breadth_mm": round(waist_w * 1000.0, 1),
        "Waist_Depth_mm": round(waist_d * 1000.0, 1),
        "Acromial_Breadth_mm": round(acromial_b * 1000.0, 1),
        "Trochanter_Height_mm": round(trochanter_h * 1000.0, 1),
        "Knee_Height_mm": round(knee_h * 1000.0, 1),
    }


def format_measurements_csv(
    measurement_specs: List[object],
    fitted_measurements: Dict[str, float],
    sculpted_measurements: Dict[str, float],
    pinned_targets: Dict[str, float],
    variable_ranges: Dict[str, Dict[str, float]],
) -> str:
    """Export Humanoit-compatible CSV table of body measurements, targets, fitted vs sculpted readouts, and dynamic bounds."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Group", "Measurement", "Unit", "Pinned", "Target", "Fitted", "With_Sculpt", "Min_Limit", "Max_Limit"])
    for m in measurement_specs:
        nm = m.name
        is_sem = m.kind.lower() == "semantic"
        unit = "score" if is_sem else "cm"
        sc = 1.0 if is_sem else 100.0
        is_pin = nm in pinned_targets
        tgt_s = f"{pinned_targets[nm] * sc:.2f}" if is_pin else ""
        fit_v = fitted_measurements.get(nm, sculpted_measurements.get(nm, 0.0)) * sc
        scl_v = sculpted_measurements.get(nm, fit_v / sc) * sc
        rng = variable_ranges.get(nm, {})
        lo_s = f"{rng['min'] * sc:.2f}" if "min" in rng else ""
        hi_s = f"{rng['max'] * sc:.2f}" if "max" in rng else ""
        writer.writerow([m.category, nm, unit, "Yes" if is_pin else "No", tgt_s, f"{fit_v:.2f}", f"{scl_v:.2f}", lo_s, hi_s])
    return buf.getvalue()
