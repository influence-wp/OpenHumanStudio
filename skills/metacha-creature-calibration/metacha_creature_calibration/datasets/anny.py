"""Neutral identities only. The optional ANny model supplies the registered topology."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..core.specs import ArchetypeSpec, SkeletonSpec, MeasurementContourSpec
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


def sample_anny(num_identities=216, seed=42):
    import anny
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

    skeleton = SkeletonSpec(joint_names, parent_indices, local_t, np.zeros_like(local_t))
    measurements = _build_metahuman_measurements(base_v, base_j_world, joint_names, skin_w=skin_w)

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
        measurements=measurements, landmarks=landmarks,
    )
    pheno_labels = list(model.phenotype_labels)
    local_labels = list(model.local_change_labels)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(local_labels)}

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
    samples = [BodySample(sample_id=f"anny_body_{i:03d}", neutral_vertices=all_v[i],
                          world_joints=all_j[i], semantic_attributes=sem_dicts[i])
               for i in range(num_identities)]
    return BodyDataset(archetype, samples)
