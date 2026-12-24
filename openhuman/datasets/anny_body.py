"""Industrial v2 Open-Source Naver `anny` (MakeHuman CC0) Full-Body Dataset Adapter.

Builds a full MetaHuman-class BodyDataset on 13,718 vertices / 27,420 triangles / 163 bones:
- Samples 11 global semantic phenotypes + 256 real anatomical local body morphs (local_changes='all')
- 19 soft-weighted anatomical body regions (L/R symmetric) for fine regional PCA & sculpting
- 10 independent SkeletonProportionSpec controls (torso/neck/head/shoulders/arms/hands/pelvis/legs)
- 8 real anthropometric measurements (height, shoulder_width, chest, waist, hip, upperarm, thigh, calf)
- Real Twist-Swing forearm/arm rules + Shoulder/Hip quaternion RBF solvers
- Optional multi-pose ROM generation so Adaptive RBF SparseMatrixPCA is trained alongside Skinning PCA
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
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


def _blender_to_yup(pts: np.ndarray, z_floor: float) -> np.ndarray:
    """Proper rotation (det=+1) from Blender Z-up (-Y front) to Y-up (+Z front), grounded at Y=0."""
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2] - z_floor
    out[..., 2] = -pts[..., 1]
    return out


def _extract_contour_ring(
    verts_yup: np.ndarray,
    center_x: float,
    y_target: float,
    band_y: float = 0.015,
    max_rad_x: float = 0.24,
    valid_mask: Optional[np.ndarray] = None,
    n_bins: int = 24,
) -> List[int]:
    """Extract clean, non-zigzag closed contour loop (1 vertex per angular bin, closest to slice plane)."""
    mask = (np.abs(verts_yup[:, 1] - y_target) < band_y) & (np.abs(verts_yup[:, 0] - center_x) < max_rad_x)
    if valid_mask is not None:
        mask = mask & valid_mask
    cand = np.where(mask)[0]
    if len(cand) < 8:
        return []
    pts = verts_yup[cand]
    cx, cz = float(pts[:, 0].mean()), float(pts[:, 2].mean())
    angles = np.arctan2(pts[:, 2] - cz, pts[:, 0] - cx)  # [-pi, pi]
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    ring: List[int] = []
    for b in range(n_bins):
        in_bin = np.where((angles >= bin_edges[b]) & (angles < bin_edges[b + 1]))[0]
        if len(in_bin) == 0:
            continue
        # Pick the single vertex in this angular sector closest to y_target (zero up/down zigzag!)
        best = in_bin[int(np.argmin(np.abs(pts[in_bin, 1] - y_target)))]
        ring.append(int(cand[best]))
    return ring


def _extract_bone_plane_ring(
    verts_yup: np.ndarray,
    center_pt: np.ndarray,
    bone_axis: np.ndarray,
    band: float = 0.016,
    max_rad: float = 0.085,
    valid_mask: Optional[np.ndarray] = None,
    n_bins: int = 20,
) -> List[int]:
    """Extract clean single-ring cross-section loop perpendicular to a limb bone axis (zero zigzag)."""
    ax = bone_axis.astype(np.float32)
    ax = ax / (float(np.linalg.norm(ax)) + 1e-8)
    rel = verts_yup - center_pt[None, :]
    along = rel @ ax
    perp = rel - along[:, None] * ax[None, :]
    r_perp = np.linalg.norm(perp, axis=1)
    mask = (np.abs(along) < band) & (r_perp < max_rad)
    if valid_mask is not None:
        mask = mask & valid_mask
    cand = np.where(mask)[0]
    if len(cand) < 8:
        return []
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(ax, ref))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = np.cross(ax, ref)
    u /= float(np.linalg.norm(u)) + 1e-8
    v = np.cross(ax, u)
    p_cand = perp[cand]
    angles = np.arctan2(p_cand @ v, p_cand @ u)
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    ring: List[int] = []
    for b in range(n_bins):
        in_bin = np.where((angles >= bin_edges[b]) & (angles < bin_edges[b + 1]))[0]
        if len(in_bin) == 0:
            continue
        best = in_bin[int(np.argmin(np.abs(along[cand[in_bin]])))]
        ring.append(int(cand[best]))
    return ring


def _build_metahuman_measurements(
    base_v: np.ndarray,
    base_j_world: np.ndarray,
    joint_names: List[str],
    skin_w: Optional[np.ndarray] = None,
) -> List[MeasurementContourSpec]:
    """Build MetaHuman-aligned 26 body measurement catalog (all 5 BodyMeasurement kinds + 7-stage solve_hierarchy).

    Uses skinning-filtered single-ring angular binning so Chest/Waist/Hip exclude arms and limb rings
    (Bicep/Forearm/Wrist/Hand) have exact anatomical circumferences without zigzag inflation.
    """
    y_min, y_max = float(base_v[:, 1].min()), float(base_v[:, 1].max())
    h = y_max - y_min
    v_floor = int(np.argmin(base_v[:, 1]))
    v_crown = int(np.argmax(base_v[:, 1]))

    def j_pos(name: str) -> Optional[np.ndarray]:
        return base_j_world[joint_names.index(name)] if name in joint_names else None

    def mask_by_bones(keywords: List[str], side: Optional[str] = None, thresh: float = 0.25) -> Optional[np.ndarray]:
        if skin_w is None:
            return None
        ids = []
        for idx, n in enumerate(joint_names):
            if side == "L" and not n.endswith(".L"):
                continue
            if side == "R" and not n.endswith(".R"):
                continue
            if any(k in n.lower() for k in keywords):
                ids.append(idx)
        if not ids:
            return None
        return skin_w[:, ids].sum(axis=1) >= thresh

    torso_mask = mask_by_bones(["spine", "pelvis", "root", "breast", "clavicle", "shoulder"], thresh=0.45)
    neck_mask = mask_by_bones(["neck", "clavicle", "spine01"], thresh=0.35)
    arm_l_mask = mask_by_bones(["upperarm", "lowerarm", "wrist"], side="L", thresh=0.35)
    hand_l_mask = mask_by_bones(["wrist", "metacarpal", "hand", "thumb", "finger"], side="L", thresh=0.40)
    leg_l_mask = mask_by_bones(["upperleg", "lowerleg"], side="L", thresh=0.40)

    def nearest_v(pt: np.ndarray, mask: Optional[np.ndarray] = None) -> int:
        if mask is not None and np.any(mask):
            idxs = np.where(mask)[0]
            return int(idxs[int(np.argmin(np.linalg.norm(base_v[idxs] - pt[None, :], axis=1)))])
        return int(np.argmin(np.linalg.norm(base_v - pt[None, :], axis=1)))

    measurements: List[MeasurementContourSpec] = [
        # ---- Stage 0: Global (Height + 3 MetaHuman Semantic constraints) ----
        MeasurementContourSpec(
            name="Height", kind="axis", vertex_indices=[v_floor, v_crown], axis=1,
            solve_stage=0, solve_regions=["global"], min_value=1.20, max_value=2.20, alias="height", category="Global",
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

    # ---- Stage 1: Pelvis / Waist / Hips / Inseam ----
    for m_name, cx, yr, max_rx, regions, alias in [
        ("Waist", 0.0, 0.62, 0.21, ["abdomen_waist", "pelvis_glutes", "joint_abdomen_waist", "joint_pelvis_glutes"], "waist_circ"),
        ("High Hip", 0.0, 0.56, 0.23, ["pelvis_glutes", "abdomen_waist", "joint_pelvis_glutes"], None),
        ("Hip", 0.0, 0.51, 0.25, ["pelvis_glutes", "joint_pelvis_glutes", "thigh_l", "thigh_r"], "hip_circ"),
    ]:
        ring = _extract_contour_ring(base_v, cx, y_min + yr * h, band_y=0.015, max_rad_x=max_rx, valid_mask=torso_mask)
        if len(ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=ring,
                    solve_stage=1, solve_regions=regions, alias=alias, category="Torso",
                )
            )

    # Inseam (crotch -> ankle) & Rise (front waist -> crotch -> back waist)
    p_pelvis = j_pos("pelvis.L")
    p_foot = j_pos("foot.L")
    crotch_v = nearest_v(np.array([0.0, y_min + 0.465 * h, 0.0], dtype=np.float32))
    if p_foot is not None:
        ankle_v = nearest_v(p_foot)
        knee_p = j_pos("lowerleg01.L")
        inseam_pts = [crotch_v, nearest_v(knee_p), ankle_v] if knee_p is not None else [crotch_v, ankle_v]
        measurements.append(
            MeasurementContourSpec(
                name="Inseam", kind="indexed_line", vertex_indices=inseam_pts,
                solve_stage=1,
                solve_regions=["pelvis_glutes", "joint_pelvis_glutes", "joint_thigh_l", "joint_thigh_r", "joint_calf_l", "joint_calf_r"],
                category="Legs",
            )
        )
    waist_f = nearest_v(np.array([0.0, y_min + 0.62 * h, 0.14], dtype=np.float32))
    waist_b = nearest_v(np.array([0.0, y_min + 0.62 * h, -0.14], dtype=np.float32))
    measurements.append(
        MeasurementContourSpec(
            name="Rise", kind="indexed_line", vertex_indices=[waist_f, crotch_v, waist_b],
            solve_stage=1, solve_regions=["pelvis_glutes", "abdomen_waist", "joint_pelvis_glutes"], category="Torso",
        )
    )

    # ---- Stage 2: Chest / Underbust / Shoulders / Torso Length ----
    for m_name, yr, max_rx, regions, alias in [
        ("Chest", 0.74, 0.24, ["chest", "back", "shoulders", "joint_shoulders", "joint_chest"], "Bust"),
        ("Underbust", 0.69, 0.22, ["chest", "back", "abdomen_waist"], None),
    ]:
        ring = _extract_contour_ring(base_v, 0.0, y_min + yr * h, band_y=0.015, max_rad_x=max_rx, valid_mask=torso_mask)
        if len(ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=ring,
                    solve_stage=2, solve_regions=regions, alias=alias, category="Torso",
                )
            )

    p_sh_l, p_sh_r = j_pos("upperarm01.L"), j_pos("upperarm01.R")
    p_neck = j_pos("neck01")
    if p_sh_l is not None and p_sh_r is not None:
        v_sh_l = nearest_v(p_sh_l)
        v_sh_r = nearest_v(p_sh_r)
        v_neck_mid = nearest_v(p_neck) if p_neck is not None else nearest_v(0.5 * (p_sh_l + p_sh_r))
        measurements.append(
            MeasurementContourSpec(
                name="Across Shoulder", kind="sampled_line", vertex_indices=[v_sh_l, v_neck_mid, v_sh_r],
                solve_stage=2, solve_regions=["shoulders", "joint_shoulders", "chest", "back"],
                alias="shoulder_width", category="Torso",
            )
        )
        measurements.append(
            MeasurementContourSpec(
                name="Shoulder Height", kind="axis", vertex_indices=[v_floor, v_sh_l], axis=1,
                solve_stage=2, solve_regions=["shoulders", "joint_shoulders", "joint_chest", "joint_abdomen_waist"],
                category="Torso",
            )
        )
    if p_neck is not None:
        v_nb = nearest_v(p_neck)
        measurements.append(
            MeasurementContourSpec(
                name="Neck to Waist", kind="indexed_line", vertex_indices=[v_nb, waist_f],
                solve_stage=2, solve_regions=["chest", "back", "abdomen_waist", "joint_chest", "joint_abdomen_waist"],
                category="Torso",
            )
        )

    # ---- Stage 3: Arms (Upper/Lower Arm Length + Bicep / Forearm / Wrist) ----
    p_elb_l = j_pos("lowerarm01.L")
    p_wr_l = j_pos("wrist.L")
    if p_sh_l is not None and p_elb_l is not None:
        v_sh_l = nearest_v(p_sh_l)
        v_el_l = nearest_v(p_elb_l)
        measurements.append(
            MeasurementContourSpec(
                name="Upper Arm Length", kind="sampled_line", vertex_indices=[v_sh_l, v_el_l],
                solve_stage=3, solve_regions=["upperarm_l", "upperarm_r", "joint_upperarm_l", "joint_upperarm_r"],
                category="Arms",
            )
        )
        bic_ring = _extract_bone_plane_ring(base_v, 0.5 * (p_sh_l + p_elb_l), p_elb_l - p_sh_l, band=0.018, max_rad=0.085, valid_mask=arm_l_mask)
        if len(bic_ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Bicep", kind="circumference", vertex_indices=bic_ring,
                    solve_stage=3, solve_regions=["upperarm_l", "upperarm_r"], category="Arms",
                )
            )
    if p_elb_l is not None and p_wr_l is not None:
        v_el_l = nearest_v(p_elb_l)
        v_wr_l = nearest_v(p_wr_l)
        measurements.append(
            MeasurementContourSpec(
                name="Lower Arm Length", kind="sampled_line", vertex_indices=[v_el_l, v_wr_l],
                solve_stage=3, solve_regions=["forearm_l", "forearm_r", "joint_forearm_l", "joint_forearm_r"],
                category="Arms",
            )
        )
        fa_ring = _extract_bone_plane_ring(base_v, 0.58 * p_elb_l + 0.42 * p_wr_l, p_wr_l - p_elb_l, band=0.018, max_rad=0.075, valid_mask=arm_l_mask)
        if len(fa_ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Forearm", kind="circumference", vertex_indices=fa_ring,
                    solve_stage=3, solve_regions=["forearm_l", "forearm_r"], category="Arms",
                )
            )
        wr_ring = _extract_bone_plane_ring(base_v, 0.10 * p_elb_l + 0.90 * p_wr_l, p_wr_l - p_elb_l, band=0.016, max_rad=0.055, valid_mask=arm_l_mask)
        if len(wr_ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Wrist", kind="circumference", vertex_indices=wr_ring,
                    solve_stage=3, solve_regions=["forearm_l", "forearm_r", "hand_l", "hand_r"], category="Arms",
                )
            )

    # ---- Stage 4: Legs (Thigh / Knee / Calf) ----
    for m_name, yr, max_rx, regions, alias in [
        ("Thigh", 0.42, 0.12, ["thigh_l", "thigh_r"], "thigh_l_circ"),
        ("Knee", 0.29, 0.095, ["thigh_l", "thigh_r", "calf_l", "calf_r"], None),
        ("Calf", 0.20, 0.085, ["calf_l", "calf_r"], "calf_l_circ"),
    ]:
        ring = _extract_contour_ring(base_v, 0.10, y_min + yr * h, band_y=0.015, max_rad_x=max_rx, valid_mask=leg_l_mask)
        if len(ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=ring,
                    solve_stage=4, solve_regions=regions, alias=alias, category="Legs",
                )
            )

    # ---- Stage 5: Neck (Neck Base / Neck / Neck Length) ----
    for m_name, yr, max_rx, regions in [
        ("Neck Base", 0.835, 0.095, ["neck", "shoulders"]),
        ("Neck", 0.865, 0.080, ["neck", "joint_neck"]),
    ]:
        ring = _extract_contour_ring(base_v, 0.0, y_min + yr * h, band_y=0.015, max_rad_x=max_rx, valid_mask=neck_mask)
        if len(ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name=m_name, kind="circumference", vertex_indices=ring,
                    solve_stage=5, solve_regions=regions, category="Neck & Hands",
                )
            )
    p_head = j_pos("head")
    if p_neck is not None and p_head is not None:
        measurements.append(
            MeasurementContourSpec(
                name="Neck Length", kind="indexed_line", vertex_indices=[nearest_v(p_neck), nearest_v(p_head)],
                solve_stage=5, solve_regions=["neck", "joint_neck"], category="Neck & Hands",
            )
        )

    # ---- Stage 6: Hands ----
    p_hand_l = j_pos("metacarpal2.L")
    if p_wr_l is not None and p_hand_l is not None:
        hc_ring = _extract_bone_plane_ring(base_v, p_hand_l, p_hand_l - p_wr_l, band=0.018, max_rad=0.060, valid_mask=hand_l_mask)
        if len(hc_ring) >= 8:
            measurements.append(
                MeasurementContourSpec(
                    name="Hand Circumference", kind="circumference", vertex_indices=hc_ring,
                    solve_stage=6, solve_regions=["hand_l", "hand_r", "joint_hand_l", "joint_hand_r"],
                    category="Neck & Hands",
                )
            )

    return measurements


def _build_soft_body_regions(
    verts: np.ndarray,
    joints: np.ndarray,
    joint_names: List[str],
    skin_w: np.ndarray,
) -> List[PatchSpec]:
    """Build 19 smooth, overlapping anatomical body regions driven by bone skinning weights + spatial falloff."""
    V = verts.shape[0]
    name_to_idx = {n: i for i, n in enumerate(joint_names)}

    def bones_matching(keywords: List[str], side: Optional[str] = None) -> List[int]:
        out = []
        for idx, n in enumerate(joint_names):
            nl = n.lower()
            if side == "L" and not n.endswith(".L"):
                continue
            if side == "R" and not n.endswith(".R"):
                continue
            if any(k in nl for k in keywords):
                out.append(idx)
        return out

    region_defs: List[Tuple[str, List[int], Optional[str], Optional[np.ndarray]]] = [
        ("head", bones_matching(["head", "jaw", "eye", "oris", "levator", "orbicularis", "oculi", "temporalis", "risorius", "tongue", "special"]), None, None),
        ("neck", bones_matching(["neck"]), None, None),
        ("shoulders", bones_matching(["clavicle", "shoulder"]), None, None),
        ("chest", bones_matching(["spine02", "spine01", "breast"]), None, (verts[:, 2] >= -0.02)),
        ("back", bones_matching(["spine03", "spine02", "spine01", "clavicle"]), None, (verts[:, 2] < 0.0)),
        ("abdomen_waist", bones_matching(["spine04", "spine03"]), None, None),
        ("pelvis_glutes", bones_matching(["root", "pelvis", "spine05"]), None, None),
        ("upperarm_l", bones_matching(["upperarm"], "L"), "upperarm_r", None),
        ("upperarm_r", bones_matching(["upperarm"], "R"), "upperarm_l", None),
        ("forearm_l", bones_matching(["lowerarm"], "L"), "forearm_r", None),
        ("forearm_r", bones_matching(["lowerarm"], "R"), "forearm_l", None),
        ("hand_l", bones_matching(["wrist", "metacarpal", "finger", "thumb", "hand"], "L"), "hand_r", None),
        ("hand_r", bones_matching(["wrist", "metacarpal", "finger", "thumb", "hand"], "R"), "hand_l", None),
        ("thigh_l", bones_matching(["upperleg"], "L"), "thigh_r", None),
        ("thigh_r", bones_matching(["upperleg"], "R"), "thigh_l", None),
        ("calf_l", bones_matching(["lowerleg"], "L"), "calf_r", None),
        ("calf_r", bones_matching(["lowerleg"], "R"), "calf_l", None),
        ("foot_l", bones_matching(["foot", "toe"], "L"), "foot_r", None),
        ("foot_r", bones_matching(["foot", "toe"], "R"), "foot_l", None),
    ]

    regions: List[PatchSpec] = []
    for rname, j_idxs, partner, spatial_mask in region_defs:
        if not j_idxs:
            continue
        w = skin_w[:, j_idxs].sum(axis=1).astype(np.float32)
        if spatial_mask is not None:
            # Soft ramp along Z for chest vs back split
            z_ramp = np.clip((verts[:, 2] + 0.04) / 0.08, 0.0, 1.0) if rname == "chest" else np.clip((-verts[:, 2] + 0.04) / 0.08, 0.0, 1.0)
            w = w * z_ramp.astype(np.float32)
        # Smooth power shaping so transitions across joint borders are C1-continuous
        w = np.clip(w, 0.0, 1.0)
        active = np.where(w > 0.03)[0].astype(np.int32)
        if len(active) >= 16:
            giz = int(active[np.argmax(w[active])])
            regions.append(PatchSpec(rname, active, w[active], symmetric_partner=partner, gizmo_vertex_index=giz))

    return regions


def _build_skeleton_proportions(joint_names: List[str]) -> List[SkeletonProportionSpec]:
    """Define 10 independent anatomical bone-proportion control groups (BodyAttribute::Skeleton)."""
    def find(keys: List[str]) -> List[int]:
        return [i for i, n in enumerate(joint_names) if any(k in n.lower() for k in keys)]

    defs = [
        ("torso_length", find(["spine01", "spine02", "spine03", "spine04"]), [1], 0.80, 1.20),
        ("neck_length", find(["neck01", "neck02", "neck03"]), [1], 0.75, 1.25),
        ("head_scale", find(["head"]), [0, 1, 2], 0.82, 1.18),
        ("shoulder_width", find(["clavicle", "shoulder01"]), [0], 0.80, 1.22),
        ("upperarm_length", find(["upperarm02", "lowerarm01"]), [0, 1, 2], 0.80, 1.20),
        ("forearm_length", find(["lowerarm02", "wrist"]), [0, 1, 2], 0.80, 1.20),
        ("hand_size", find(["metacarpal", "finger"]), [0, 1, 2], 0.80, 1.20),
        ("pelvis_width", find(["pelvis.l", "pelvis.r", "upperleg01"]), [0], 0.80, 1.22),
        ("thigh_length", find(["upperleg02", "lowerleg01"]), [1], 0.80, 1.22),
        ("calf_length", find(["lowerleg02", "foot."]), [1], 0.80, 1.22),
    ]
    return [
        SkeletonProportionSpec(name, idxs, axes, lo, hi)
        for name, idxs, axes, lo, hi in defs
        if len(idxs) > 0
    ]


class AnnyBodyAdapter:
    """Sample real MakeHuman-topology human bodies (13.7k verts, 163 bones, 256 local morphs) from Naver `anny`."""

    @staticmethod
    def is_available() -> bool:
        try:
            import anny  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def sample_body_dataset(
        cls,
        num_identities: int = 120,
        include_rom_poses: bool = True,
        rom_identity_count: int = 16,
        seed: int = 42,
        include_face_changes: bool = False,
    ) -> BodyDataset:
        """Sample diverse real anatomical human bodies using 11 phenotypes + 256 local morphs + ROM poses."""
        try:
            import anny
        except ImportError as exc:
            raise ImportError("Naver `anny` is not installed. Run `pip install anny` first.") from exc

        model = anny.Anny(rig="anny", local_changes="all", phenotypes="all")
        model.eval()
        rng = np.random.default_rng(seed)

        with torch.no_grad():
            neutral_out = model()
            raw_v = neutral_out["rest_vertices"][0].detach().cpu().numpy().astype(np.float32)
            raw_j = neutral_out["rest_bone_heads"][0].detach().cpu().numpy().astype(np.float32)
            z_floor = float(raw_v[:, 2].min())

            base_v = _blender_to_yup(raw_v, z_floor)
            base_j_world = _blender_to_yup(raw_j, z_floor)

            faces = model.faces.detach().cpu().numpy().astype(np.int32)
            if faces.shape[1] == 4:
                faces = np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]).astype(np.int32)

            joint_names = list(model.bone_labels)
            parent_indices = [int(p) for p in model.bone_parents]
            V = base_v.shape[0]
            J = len(joint_names)

            local_t = np.array(
                [base_j_world[j] if p < 0 else (base_j_world[j] - base_j_world[p]) for j, p in enumerate(parent_indices)],
                dtype=np.float32,
            )

            # Expand sparse (V, K) bone indices & weights to normalized dense (V, J)
            vbi = model.vertex_bone_indices.detach().cpu().numpy()
            vbw = model.vertex_bone_weights.detach().cpu().numpy().astype(np.float32)
            skin_w = np.zeros((V, J), dtype=np.float32)
            for k in range(vbi.shape[1]):
                valid = (vbi[:, k] >= 0) & (vbi[:, k] < J) & (vbw[:, k] > 0)
                skin_w[valid, vbi[valid, k]] += vbw[valid, k]
            row_sum = skin_w.sum(axis=1, keepdims=True)
            skin_w = np.where(row_sum > 1e-8, skin_w / np.maximum(row_sum, 1e-8), 0.0)
            skin_w[row_sum[:, 0] <= 1e-8, 0] = 1.0

        # Mark secondary twist / shoulder / clavicle / corrective helper bones as dependent so RBF & TwistSwing drive them!
        dep_joints = [
            i for i, n in enumerate(joint_names)
            if any(k in n.lower() for k in ["lowerarm02", "upperarm02", "upperleg02", "lowerleg02", "breast", "clavicle", "shoulder01"])
        ]
        core_joints = [i for i in range(J) if i not in set(dep_joints)]

        skeleton = SkeletonSpec(
            joint_names=joint_names,
            parent_indices=parent_indices,
            rest_local_translations=local_t,
            rest_local_rotations_xyz=np.zeros_like(local_t),
            core_joint_indices=core_joints,
            dependent_joint_indices=dep_joints,
        )

        # 19 anatomical soft regions + 10 skeleton proportion groups
        regions = _build_soft_body_regions(base_v, base_j_world, joint_names, skin_w)
        skel_props = _build_skeleton_proportions(joint_names)

        # MetaHuman-aligned 26 anthropometric & semantic body measurement catalog (all 5 BodyMeasurement types + 7 solve stages!)
        measurements = _build_metahuman_measurements(base_v, base_j_world, joint_names, skin_w=skin_w)

        # Real Twist-Swing & Quaternion RBF Solvers on major limb joints
        twist_swings: List[TwistSwingSpec] = []
        for drv, out_j, nm in [
            ("lowerarm01.L", "lowerarm02.L", "forearm_l_twist"),
            ("lowerarm01.R", "lowerarm02.R", "forearm_r_twist"),
            ("upperarm01.L", "upperarm02.L", "upperarm_l_twist"),
            ("upperarm01.R", "upperarm02.R", "upperarm_r_twist"),
        ]:
            if drv in joint_names and out_j in joint_names:
                twist_swings.append(
                    TwistSwingSpec(nm, joint_names.index(drv), "x", [joint_names.index(out_j)], [0.5], [0.0])
                )

        q_rest = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        q_arm_l_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, 0.0, 1.05]))).numpy()
        q_arm_l_fwd = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, 1.0, 0.0]))).numpy()
        q_arm_r_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, 0.0, -1.05]))).numpy()
        q_arm_r_fwd = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, -1.0, 0.0]))).numpy()
        q_elb_l_bend = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([0.0, -1.35, 0.0]))).numpy()
        q_leg_l_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([-1.0, 0.0, 0.0]))).numpy()
        q_leg_r_up = matrix_to_quaternion(euler_xyz_to_matrix(torch.tensor([-1.0, 0.0, 0.0]))).numpy()

        rbf_solvers: List[RBFSolverSpec] = []
        ctrl_off = 0
        if "upperarm01.L" in joint_names:
            rbf_solvers.append(
                RBFSolverSpec(
                    "upperarm_l_rbf",
                    [joint_names.index("upperarm01.L")],
                    ["rest", "arm_l_up", "arm_l_fwd"],
                    np.stack([[q_rest], [q_arm_l_up], [q_arm_l_fwd]], axis=0).astype(np.float32),
                    [ctrl_off, ctrl_off + 1, ctrl_off + 2],
                    radius=1.05,
                    kernel="gaussian",
                    solver_type="interpolative",
                    automatic_radius=False,
                )
            )
            ctrl_off += 3
        if "upperarm01.R" in joint_names:
            rbf_solvers.append(
                RBFSolverSpec(
                    "upperarm_r_rbf",
                    [joint_names.index("upperarm01.R")],
                    ["rest", "arm_r_up", "arm_r_fwd"],
                    np.stack([[q_rest], [q_arm_r_up], [q_arm_r_fwd]], axis=0).astype(np.float32),
                    [ctrl_off, ctrl_off + 1, ctrl_off + 2],
                    radius=1.05,
                    kernel="gaussian",
                    solver_type="interpolative",
                    automatic_radius=False,
                )
            )
            ctrl_off += 3
        if "lowerarm01.L" in joint_names:
            rbf_solvers.append(
                RBFSolverSpec(
                    "elbow_l_rbf",
                    [joint_names.index("lowerarm01.L")],
                    ["rest", "elbow_l_bend"],
                    np.stack([[q_rest], [q_elb_l_bend]], axis=0).astype(np.float32),
                    [ctrl_off, ctrl_off + 1],
                    radius=1.15,
                    kernel="gaussian",
                    solver_type="interpolative",
                    automatic_radius=False,
                )
            )
            ctrl_off += 2
        if "upperleg01.L" in joint_names:
            rbf_solvers.append(
                RBFSolverSpec(
                    "thigh_l_rbf",
                    [joint_names.index("upperleg01.L")],
                    ["rest", "leg_l_up"],
                    np.stack([[q_rest], [q_leg_l_up]], axis=0).astype(np.float32),
                    [ctrl_off, ctrl_off + 1],
                    radius=1.05,
                    kernel="gaussian",
                    solver_type="interpolative",
                    automatic_radius=False,
                )
            )
            ctrl_off += 2
        if "upperleg01.R" in joint_names:
            rbf_solvers.append(
                RBFSolverSpec(
                    "thigh_r_rbf",
                    [joint_names.index("upperleg01.R")],
                    ["rest", "leg_r_up"],
                    np.stack([[q_rest], [q_leg_r_up]], axis=0).astype(np.float32),
                    [ctrl_off, ctrl_off + 1],
                    radius=1.05,
                    kernel="gaussian",
                    solver_type="interpolative",
                    automatic_radius=False,
                )
            )
            ctrl_off += 2

        rig_schema = RigSchema(rbf_solvers=rbf_solvers, twist_swings=twist_swings)

        landmarks = {
            "head_top": int(np.argmax(base_v[:, 1])),
            "left_hand": int(np.argmax(base_v[:, 0])),
            "right_hand": int(np.argmin(base_v[:, 0])),
        }

        archetype = ArchetypeSpec(
            name="anny_makehuman_body_v2",
            domain="body",
            up_axis="Y",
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

        # Sample diverse, anatomically clean, bilaterally symmetric real human bodies:
        #   - Exclude facial-only morphs & non-anatomical rigid detachment/scoliosis morphs
        #     (`*-trans-out`, `*-trans-up`, `*-trans-forward`, `head-angle-out`, `*-valgus`,
        #      and segmented `l/r-*-scale-vert-incr` that fight `measure-*-length` and pinch elbows/knees!)
        #   - Pair every `l-*` and `r-*` morph identically so bilateral human bodies have zero scoliosis
        #     and zero skeleton-mesh detachment!
        pheno_labels = list(model.phenotype_labels)
        local_labels = list(model.local_change_labels)
        label_to_idx = {lbl: idx for idx, lbl in enumerate(local_labels)}

        exclude_prefixes = (
            "chin-", "eyebrows-", "forehead-", "nose-", "mouth-",
            "l-eye-", "r-eye-", "l-cheek-", "r-cheek-", "l-ear-", "r-ear-",
        )
        exclude_substrings = (
            "-trans-out", "-trans-up", "-trans-forward",
            "head-angle-out", "-leg-valgus", "stomach-pregnant", "bulge-",
            "-upperarm-scale-vert-", "-lowerarm-scale-vert-",
            "-upperleg-scale-vert-", "-lowerleg-scale-vert-",
        )
        sym_morph_groups: List[List[int]] = []
        seen_morphs: set = set()
        for idx, lbl in enumerate(local_labels):
            if idx in seen_morphs:
                continue
            if not include_face_changes and lbl.startswith(exclude_prefixes):
                continue
            if any(sub in lbl for sub in exclude_substrings):
                continue
            if lbl.startswith("l-"):
                partner_lbl = "r-" + lbl[2:]
                if partner_lbl in label_to_idx:
                    p_idx = label_to_idx[partner_lbl]
                    sym_morph_groups.append([idx, p_idx])
                    seen_morphs.add(idx)
                    seen_morphs.add(p_idx)
                    continue
            elif lbl.startswith("r-"):
                partner_lbl = "l-" + lbl[2:]
                if partner_lbl in label_to_idx:
                    p_idx = label_to_idx[partner_lbl]
                    sym_morph_groups.append([p_idx, idx])
                    seen_morphs.add(idx)
                    seen_morphs.add(p_idx)
                    continue
            sym_morph_groups.append([idx])
            seen_morphs.add(idx)

        P_dim = len(pheno_labels)
        L_dim = len(local_labels)

        pheno_batch = np.zeros((num_identities, P_dim), dtype=np.float32)
        local_batch = np.zeros((num_identities, L_dim), dtype=np.float32)
        sem_dicts: List[Dict[str, float]] = []

        for i in range(num_identities):
            sem: Dict[str, float] = {}
            for pi, k in enumerate(pheno_labels):
                if k == "age":
                    val = float(rng.uniform(0.58, 0.90))
                elif k in ("gender", "muscle", "weight", "height", "proportions"):
                    val = float(rng.uniform(0.08, 0.92))
                elif k in ("african", "asian", "caucasian"):
                    val = float(rng.uniform(0.0, 1.0))
                else:
                    val = float(rng.uniform(0.20, 0.80))
                pheno_batch[i, pi] = val
                sem[k] = val
            sem_dicts.append(sem)

            # Activate smooth, bilaterally paired anatomical body variations (keep first 20 pure phenotype anchors!)
            if i >= min(20, num_identities // 3):
                for grp in sym_morph_groups:
                    v_m = float(np.clip(rng.normal(0.0, 0.22), -0.55, 0.55))
                    for g_idx in grp:
                        local_batch[i, g_idx] = v_m

        # Evaluate all N bodies in fast mini-batches
        all_v = np.zeros((num_identities, V, 3), dtype=np.float32)
        all_j = np.zeros((num_identities, J, 3), dtype=np.float32)
        bs = 32
        with torch.no_grad():
            for start in range(0, num_identities, bs):
                end = min(start + bs, num_identities)
                p_t = torch.tensor(pheno_batch[start:end], dtype=torch.float32)
                l_t = torch.tensor(local_batch[start:end], dtype=torch.float32)
                out = model(phenotype_kwargs=p_t, local_changes_kwargs=l_t)
                rv = out["rest_vertices"].detach().cpu().numpy()
                rj = out["rest_bone_heads"].detach().cpu().numpy()
                for b in range(end - start):
                    zf = float(rv[b, :, 2].min())
                    all_v[start + b] = _blender_to_yup(rv[b], zf)
                    all_j[start + b] = _blender_to_yup(rj[b], zf)

        # Generate rich bilateral anatomical ROM pose frames (scapulohumeral rhythm + bicep/deltoid/glute volume preservation!)
        rbf_layer = RBFLogicLayer(rbf_solvers)
        ts_layer = TwistSwingLayer(twist_swings)
        def j_idx_opt(name: str) -> int:
            return joint_names.index(name) if name in joint_names else -1

        uarm_l, uarm_r = j_idx_opt("upperarm01.L"), j_idx_opt("upperarm01.R")
        uarm2_l, uarm2_r = j_idx_opt("upperarm02.L"), j_idx_opt("upperarm02.R")
        larm_l, larm2_l = j_idx_opt("lowerarm01.L"), j_idx_opt("lowerarm02.L")
        clav_l, clav_r = j_idx_opt("clavicle.L"), j_idx_opt("clavicle.R")
        sh_l, sh_r = j_idx_opt("shoulder01.L"), j_idx_opt("shoulder01.R")
        uleg_l, uleg_r = j_idx_opt("upperleg01.L"), j_idx_opt("upperleg01.R")
        uleg2_l, uleg2_r = j_idx_opt("upperleg02.L"), j_idx_opt("upperleg02.R")

        # Map pose_name -> rbf control column index
        pose_col: Dict[str, int] = {}
        for s_rbf in rbf_solvers:
            for pn, ci in zip(s_rbf.pose_names, s_rbf.pose_control_indices):
                pose_col[pn] = ci

        rom_rots: List[np.ndarray] = []
        if include_rom_poses:
            for j_i, euler in [
                (uarm_l, [0.0, 0.0, 1.05]),
                (uarm_l, [0.0, 1.00, 0.0]),
                (uarm_r, [0.0, 0.0, -1.05]),
                (uarm_r, [0.0, -1.00, 0.0]),
                (larm_l, [0.0, -1.35, 0.0]),
                (uleg_l, [-1.00, 0.0, 0.0]),
                (uleg_r, [-1.00, 0.0, 0.0]),
            ]:
                if j_i >= 0:
                    r = np.zeros((J, 3), dtype=np.float32)
                    r[j_i] = euler
                    rom_rots.append(r)

        samples: List[BodySample] = []
        for i in range(num_identities):
            pose_frames = []
            if rom_rots and i < rom_identity_count:
                j_i = all_j[i]
                lt_i = np.array(
                    [j_i[j] if p < 0 else (j_i[j] - j_i[p]) for j, p in enumerate(parent_indices)],
                    dtype=np.float32,
                )
                lt_t = torch.tensor(lt_i, dtype=torch.float32)
                lr_t = torch.zeros_like(lt_t)
                _, inv_b = compute_bind_matrices(lt_t, lr_t, parent_indices)
                v_t = torch.tensor(all_v[i], dtype=torch.float32)
                sw_t = torch.tensor(skin_w, dtype=torch.float32)

                # Muscle/weight-modulated anatomical shoulder scapulohumeral rhythm + bicep/deltoid/glute volume preservation
                muscle_f = float(0.75 + 0.65 * sem_dicts[i].get("muscle", 0.5) + 0.35 * sem_dicts[i].get("weight", 0.5))
                gt_rbf = torch.zeros(J * 6, ctrl_off, dtype=torch.float32)
                # Left arm raise: clavicle elevates (+0.26 rad Z) + shoulder lifts + deltoid/bicep preserves volume!
                if "arm_l_up" in pose_col:
                    c = pose_col["arm_l_up"]
                    if clav_l >= 0:
                        gt_rbf[clav_l * 6 + 5, c] = 0.26 * (0.85 + 0.15 * muscle_f)  # scapulohumeral elevation!
                        gt_rbf[clav_l * 6 + 1, c] = 0.012 * muscle_f
                    if sh_l >= 0:
                        gt_rbf[sh_l * 6 + 1, c] = 0.014 * muscle_f
                        gt_rbf[sh_l * 6 + 5, c] = 0.18
                    if uarm2_l >= 0:
                        gt_rbf[uarm2_l * 6 + 1, c] = 0.018 * muscle_f
                if "arm_l_fwd" in pose_col:
                    c = pose_col["arm_l_fwd"]
                    if clav_l >= 0:
                        gt_rbf[clav_l * 6 + 4, c] = 0.22
                    if sh_l >= 0:
                        gt_rbf[sh_l * 6 + 2, c] = 0.014 * muscle_f
                    if uarm2_l >= 0:
                        gt_rbf[uarm2_l * 6 + 2, c] = 0.016 * muscle_f
                # Right arm raise/fwd (symmetric mirror!)
                if "arm_r_up" in pose_col:
                    c = pose_col["arm_r_up"]
                    if clav_r >= 0:
                        gt_rbf[clav_r * 6 + 5, c] = -0.26 * (0.85 + 0.15 * muscle_f)
                        gt_rbf[clav_r * 6 + 1, c] = 0.012 * muscle_f
                    if sh_r >= 0:
                        gt_rbf[sh_r * 6 + 1, c] = 0.014 * muscle_f
                        gt_rbf[sh_r * 6 + 5, c] = -0.18
                    if uarm2_r >= 0:
                        gt_rbf[uarm2_r * 6 + 1, c] = 0.018 * muscle_f
                if "arm_r_fwd" in pose_col:
                    c = pose_col["arm_r_fwd"]
                    if clav_r >= 0:
                        gt_rbf[clav_r * 6 + 4, c] = -0.22
                    if sh_r >= 0:
                        gt_rbf[sh_r * 6 + 2, c] = 0.014 * muscle_f
                    if uarm2_r >= 0:
                        gt_rbf[uarm2_r * 6 + 2, c] = 0.016 * muscle_f
                # Left elbow bend: bicep peak bulge + forearm inner-crease volume preservation!
                if "elbow_l_bend" in pose_col:
                    c = pose_col["elbow_l_bend"]
                    if uarm2_l >= 0:
                        gt_rbf[uarm2_l * 6 + 1, c] = 0.015 * muscle_f
                        gt_rbf[uarm2_l * 6 + 2, c] = 0.010 * muscle_f
                    if larm2_l >= 0:
                        gt_rbf[larm2_l * 6 + 2, c] = 0.012 * muscle_f
                        gt_rbf[larm2_l * 6 + 1, c] = 0.008 * muscle_f
                # Left & right thigh raise: glute/hip-crease volume relief!
                if "leg_l_up" in pose_col and uleg2_l >= 0:
                    c = pose_col["leg_l_up"]
                    gt_rbf[uleg2_l * 6 + 1, c] = 0.018 * muscle_f
                    gt_rbf[uleg2_l * 6 + 2, c] = 0.012 * muscle_f
                if "leg_r_up" in pose_col and uleg2_r >= 0:
                    c = pose_col["leg_r_up"]
                    gt_rbf[uleg2_r * 6 + 1, c] = 0.018 * muscle_f
                    gt_rbf[uleg2_r * 6 + 2, c] = 0.012 * muscle_f

                for rot_np in rom_rots:
                    rot_t = torch.tensor(rot_np, dtype=torch.float32)
                    act = rbf_layer(rot_t)
                    r_del = (gt_rbf @ act).reshape(J, 6)
                    wm = forward_kinematics(lt_t + r_del[:, :3], lr_t + ts_layer(rot_t + r_del[:, 3:6]), parent_indices)
                    pv = lbs(v_t, sw_t, wm, inv_b).numpy()
                    pose_frames.append((rot_np.copy(), pv))

            samples.append(
                BodySample(
                    sample_id=f"anny_body_{i:03d}",
                    neutral_vertices=all_v[i],
                    world_joints=all_j[i],
                    skin_weights=None,  # lets BodyTrainer compute geometrically-adapted per-body skinning PCA!
                    semantic_attributes=sem_dicts[i],
                    pose_frames=pose_frames,
                )
            )

        return BodyDataset(archetype=archetype, samples=samples)
