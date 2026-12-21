"""MetaHuman-Aligned Parametric Teeth Subsystem (mirrors UE 5.9 `FMetaHumanCharacterTeethProperties`).

Supports:
1. Exact UE 5.9 MetaHuman Teeth sculpting parameters (ToothLength, ToothSpacing, UpperShift, LowerShift,
   Overbite, Overjet, WornDown, Polycanine, RecedingGums, Narrowness, Variation) — strictly part of
   neutral Face Identity Sculpting (with transient `preview_jaw_open` ONLY to inspect teeth while editing!).
2. Procedural anatomical Upper & Lower Dental Arch + Gum mesh builder for open-source datasets
   (like Naver Anny / MakeHuman) that do not ship teeth meshes; private custom datasets can supply
   their own `teeth_upper` / `teeth_lower` meshes in `ArchetypeSpec.accessories`.
3. Rigid jaw/head bone attachment (`teeth_upper -> head`, `teeth_lower -> jaw`) so lower teeth track
   `jawOpen / jawLeft / jawRight / jawForward` naturally during OpenRigLogic animation!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class TeethProperties:
    """1:1 mirror of UE 5.9 `FMetaHumanCharacterTeethProperties` geometric sculpting parameters."""

    tooth_length: float = 0.0      # [-1, 1]
    tooth_spacing: float = 0.0     # [-1, 1]
    upper_shift: float = 0.0       # [-1, 1] vertical upper arch offset
    lower_shift: float = 0.0       # [-1, 1] vertical lower arch offset
    overbite: float = 0.0          # [-1, 1] vertical overlap of upper over lower incisors
    overjet: float = 0.0           # [-1, 1] forward protrusion of upper over lower teeth
    worn_down: float = 0.0         # [0, 1] flattens biting edges
    polycanine: float = 0.0        # [0, 1] sharpens canine tips
    receding_gums: float = 0.0     # [0, 1] retracts gum line
    narrowness: float = 0.0        # [0, 1] narrows lateral dental arch width
    variation: float = 0.0         # [0, 1] subtle natural tooth height/angle irregularity

    def to_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "TeethProperties":
        fields = cls.__dataclass_fields__
        return cls(**{k: float(d[k]) for k in fields if k in d})

    def clone(self) -> "TeethProperties":
        return TeethProperties(**self.to_dict())


def _build_single_dental_arch(
    is_upper: bool,
    arch_center: np.ndarray,  # (3,) in Y-up meters
    arch_width: float = 0.026,
    arch_depth: float = 0.025,
    gum_height: float = 0.0085,
    crown_height: float = 0.0085,
    num_teeth: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clean anatomical horseshoe dental arch (individual sculpted tooth crowns + smooth gum).

    Returns:
        vertices: (V, 3) float32
        faces: (F, 3) int32 (CCW outward normals)
        meta: (V, 4) float32 -> [arch_u (-1..1), crown_t (0=gum_root..1=biting_edge), is_gum (0/1), tooth_idx]
    """
    sign_y = -1.0 if is_upper else 1.0  # upper teeth point down (-Y); lower teeth point up (+Y)
    verts: List[np.ndarray] = []
    faces: List[List[int]] = []
    meta: List[List[float]] = []

    # 1) Smooth horseshoe gum ridge (16 angular segments x 4 cross-section rings)
    n_ang = 24
    angles = np.linspace(-0.72 * np.pi, 0.72 * np.pi, n_ang)
    # Cross-section profile (radial_offset, vertical_offset_from_gumline)
    # Inner back -> root top -> outer front -> gum edge
    prof = [
        (-0.0055, -sign_y * gum_height * 0.9),
        (-0.0015, -sign_y * gum_height * 1.05),
        (0.0035, -sign_y * gum_height * 0.65),
        (0.0038, sign_y * 0.0012),
        (-0.0045, sign_y * 0.0010),
    ]
    n_p = len(prof)
    gum_base_v = 0
    for ai, ang in enumerate(angles):
        u = float(ang / (0.72 * np.pi))  # -1..1
        # Parabolic/elliptic dental arch (front is +Z, sides are +-X)
        cx = arch_width * np.sin(ang) * (1.0 - 0.12 * (1.0 - np.cos(ang)))
        cz = arch_depth * (np.cos(ang) - 1.0)  # 0 at front incisors, negative toward molars
        nx, nz = np.sin(ang), np.cos(ang)
        for pi, (dr, dy) in enumerate(prof):
            p = arch_center + np.array([cx + nx * dr, dy, cz + nz * dr], dtype=np.float32)
            verts.append(p)
            crown_t = 0.0 if pi < 3 else 0.15
            meta.append([u, crown_t, 1.0, -1.0])

    for ai in range(n_ang - 1):
        for pi in range(n_p):
            p_next = (pi + 1) % n_p
            v00 = gum_base_v + ai * n_p + pi
            v01 = gum_base_v + ai * n_p + p_next
            v10 = gum_base_v + (ai + 1) * n_p + pi
            v11 = gum_base_v + (ai + 1) * n_p + p_next
            if is_upper:
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])
            else:
                faces.append([v00, v11, v10])
                faces.append([v00, v01, v11])

    # 2) Individual sculpted anatomical tooth crowns along the arch
    # Symmetry index from center: 0=central incisor, 1=lateral incisor, 2=canine, 3=premolar1, 4=premolar2, 5=molar
    tooth_angles = np.linspace(-0.62 * np.pi, 0.62 * np.pi, num_teeth)
    for ti, ang in enumerate(tooth_angles):
        u = float(ang / (0.62 * np.pi))
        rank = abs(ti - (num_teeth - 1) / 2.0)  # 0.5 (central) .. 5.5 (molar)
        # Anatomical tooth proportions (wider central incisors, slightly longer canines)
        is_canine = 2.0 <= rank <= 3.0
        w_half = (0.0038 if rank < 1.0 else (0.0033 if rank < 3.0 else 0.0037)) * (0.90 if not is_upper else 1.0)
        d_half = 0.0024 if rank < 2.5 else 0.0032
        h_tooth = crown_height * (1.06 if (is_upper and rank < 1.0) else (1.04 if is_canine else (0.94 if rank > 3.5 else 0.98)))
        if not is_upper:
            h_tooth *= 0.88

        cx = arch_width * np.sin(ang) * (1.0 - 0.12 * (1.0 - np.cos(ang)))
        cz = arch_depth * (np.cos(ang) - 1.0)
        # Local tangent & outward normal
        n_vec = np.array([np.sin(ang), 0.0, np.cos(ang)], dtype=np.float32)
        n_vec /= np.linalg.norm(n_vec) + 1e-8
        t_vec = np.array([np.cos(ang), 0.0, -np.sin(ang)], dtype=np.float32)

        base_idx = len(verts)
        # 4 height rings x 8 perimeter points around each rounded rectangular crown
        ring_ts = [0.0, 0.35, 0.78, 1.0]
        ring_scales = [(0.86, 0.90), (1.00, 1.02), (0.96, 0.80), (0.72, 0.35)]
        n_ring_pts = 8
        ring_thetas = np.linspace(0.0, 2.0 * np.pi, n_ring_pts, endpoint=False)
        for rt, (sx, sz) in zip(ring_ts, ring_scales):
            for th in ring_thetas:
                # Rounded square cross-section (superellipse)
                ct, st = np.cos(th), np.sin(th)
                lx = np.sign(ct) * (abs(ct) ** 0.75) * w_half * sx
                lz = np.sign(st) * (abs(st) ** 0.75) * d_half * sz
                # Slight labial curve on incisors, pointed tip on canines
                tip_extra = 0.0012 * rt if (is_canine and abs(ct) < 0.45) else 0.0
                ly = sign_y * (rt * h_tooth + tip_extra - 0.0005)
                p = arch_center + np.array([cx, 0.0, cz], dtype=np.float32) + t_vec * lx + n_vec * (lz + 0.0008)
                p[1] += ly
                verts.append(p)
                meta.append([u, float(rt), 0.0, float(ti)])

        # Side quads between height rings
        for ri in range(len(ring_ts) - 1):
            for pi in range(n_ring_pts):
                p_next = (pi + 1) % n_ring_pts
                v00 = base_idx + ri * n_ring_pts + pi
                v01 = base_idx + ri * n_ring_pts + p_next
                v10 = base_idx + (ri + 1) * n_ring_pts + pi
                v11 = base_idx + (ri + 1) * n_ring_pts + p_next
                if is_upper:
                    faces.append([v00, v01, v11])
                    faces.append([v00, v11, v10])
                else:
                    faces.append([v00, v11, v01])
                    faces.append([v00, v10, v11])

        # Cap biting edge
        tip_center_idx = len(verts)
        tip_p = arch_center + np.array([cx, sign_y * (h_tooth + (0.0014 if is_canine else 0.0)), cz], dtype=np.float32) + n_vec * 0.0006
        verts.append(tip_p)
        meta.append([u, 1.0, 0.0, float(ti)])
        top_ring_start = base_idx + (len(ring_ts) - 1) * n_ring_pts
        for pi in range(n_ring_pts):
            p_next = (pi + 1) % n_ring_pts
            if is_upper:
                faces.append([top_ring_start + pi, top_ring_start + p_next, tip_center_idx])
            else:
                faces.append([top_ring_start + p_next, top_ring_start + pi, tip_center_idx])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(meta, dtype=np.float32),
    )


def build_anatomical_teeth_for_head(
    head_vertices: np.ndarray,
    joint_positions: np.ndarray,
    joint_names: List[str],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build upper & lower teeth meshes positioned inside ANY head mesh's oral cavity."""
    # Locate mouth/lip center from facial joints or anterior lower-face geometry
    def _j_or(substr: str, fallback: np.ndarray) -> np.ndarray:
        ms = [i for i, n in enumerate(joint_names) if substr.lower() in n.lower()]
        return joint_positions[ms].mean(axis=0) if ms else fallback

    # Find anterior lip center from oris bones (MakeHuman) or mouth region
    upper_lip = _j_or("oris06", np.array([0.0, -0.028, 0.088], dtype=np.float32))
    lower_lip = _j_or("oris01", np.array([0.0, -0.042, 0.086], dtype=np.float32))
    mouth_y = 0.5 * (float(upper_lip[1]) + float(lower_lip[1]))
    mouth_z = min(float(upper_lip[2]), float(lower_lip[2])) - 0.0175  # recessed cleanly behind lips & corners!

    upper_center = np.array([0.0, mouth_y + 0.0080, mouth_z + 0.0012], dtype=np.float32)
    lower_center = np.array([0.0, mouth_y - 0.0076, mouth_z - 0.0010], dtype=np.float32)

    uv, uf, um = _build_single_dental_arch(True, upper_center, arch_width=0.0205, arch_depth=0.020, gum_height=0.0065, crown_height=0.0078)
    lv, lf, lm = _build_single_dental_arch(False, lower_center, arch_width=0.0190, arch_depth=0.0185, gum_height=0.0065, crown_height=0.0072)
    return {
        "teeth_upper": (uv, uf, um),
        "teeth_lower": (lv, lf, lm),
    }


def deform_teeth_vertices(
    base_verts: np.ndarray,
    meta: np.ndarray,  # (V, 4): [arch_u, crown_t, is_gum, tooth_idx]
    props: TeethProperties,
    is_upper: bool,
) -> np.ndarray:
    """Apply all 11 MetaHuman `TeethProperties` cleanly to an upper or lower dental arch (<0.1 ms)."""
    v = base_verts.astype(np.float32).copy()
    if len(v) == 0:
        return v

    u = meta[:, 0]         # -1..1 along arch
    crown_t = meta[:, 1]   # 0 (gum) .. 1 (biting tip)
    is_gum = meta[:, 2] > 0.5
    tooth_idx = meta[:, 3]
    sign_y = -1.0 if is_upper else 1.0
    center = v.mean(axis=0)

    # 1) Narrowness: compress lateral X arch width
    if abs(props.narrowness) > 1e-4:
        x_scale = 1.0 - 0.22 * float(np.clip(props.narrowness, 0.0, 1.0))
        v[:, 0] = center[0] + (v[:, 0] - center[0]) * x_scale

    # 2) ToothLength: lengthen/shorten crowns along vertical axis
    if abs(props.tooth_length) > 1e-4:
        dl = 0.0032 * float(np.clip(props.tooth_length, -1.0, 1.0))
        v[:, 1] += sign_y * dl * np.where(is_gum, 0.0, crown_t)

    # 3) ToothSpacing: shrink/expand individual tooth crowns around their own tooth center
    if abs(props.tooth_spacing) > 1e-4:
        sp = float(np.clip(props.tooth_spacing, -1.0, 1.0))
        scale_t = 1.0 - 0.25 * sp
        for ti in np.unique(tooth_idx):
            if ti < 0:
                continue
            m = tooth_idx == ti
            tc = v[m].mean(axis=0)
            # Only scale tangential width (X/Z), not vertical Y
            v[m, 0] = tc[0] + (v[m, 0] - tc[0]) * scale_t
            v[m, 2] = tc[2] + (v[m, 2] - tc[2]) * (0.5 + 0.5 * scale_t)

    # 4) WornDown: flatten biting tips back toward gumline
    if props.worn_down > 1e-4:
        wd = float(np.clip(props.worn_down, 0.0, 1.0))
        tip_mask = (~is_gum) & (crown_t > 0.7)
        v[tip_mask, 1] -= sign_y * 0.0022 * wd * ((crown_t[tip_mask] - 0.7) / 0.3)

    # 5) Polycanine: accentuate canine tooth tips (indices 3 & 8 on 12-tooth arch)
    if props.polycanine > 1e-4:
        pc = float(np.clip(props.polycanine, 0.0, 1.0))
        canine_m = (~is_gum) & ((np.abs(tooth_idx - 3.0) < 0.5) | (np.abs(tooth_idx - 8.0) < 0.5))
        v[canine_m, 1] += sign_y * 0.0028 * pc * (crown_t[canine_m] ** 1.5)

    # 6) RecedingGums: retract gum ridge away from biting edges
    if props.receding_gums > 1e-4:
        rg = float(np.clip(props.receding_gums, 0.0, 1.0))
        v[is_gum, 1] -= sign_y * 0.0028 * rg

    # 7) Variation: deterministic organic irregularity per tooth
    if props.variation > 1e-4:
        va = float(np.clip(props.variation, 0.0, 1.0))
        for ti in np.unique(tooth_idx):
            if ti < 0:
                continue
            m = tooth_idx == ti
            h_jit = float(np.sin(ti * 2.7 + (0.4 if is_upper else 1.9))) * 0.0014 * va
            z_jit = float(np.cos(ti * 3.3 + (1.1 if is_upper else 0.2))) * 0.0010 * va
            v[m, 1] += sign_y * h_jit * crown_t[m]
            v[m, 2] += z_jit * crown_t[m]

    # 8) UpperShift / LowerShift + Overbite / Overjet
    if is_upper:
        v[:, 1] += 0.0040 * float(np.clip(props.upper_shift, -1.0, 1.0))
        v[:, 1] -= 0.0025 * float(np.clip(props.overbite, -1.0, 1.0))
        v[:, 2] += 0.0030 * float(np.clip(props.overjet, -1.0, 1.0))
    else:
        v[:, 1] += 0.0040 * float(np.clip(props.lower_shift, -1.0, 1.0))
        v[:, 1] += 0.0015 * float(np.clip(props.overbite, -1.0, 1.0))
        v[:, 2] -= 0.0020 * float(np.clip(props.overjet, -1.0, 1.0))

    return v
