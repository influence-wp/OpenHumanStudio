"""Humanoit-aligned Direct Face Sculpting, Precision Wendland RBF, Surface Smoothing & Expression Presets.

100% topology-agnostic — operates directly on any OpenHumanStudio `PatchBlendModel` + `OpenRigLogic`:
1. `discover_face_landmarks`: auto-discovers ~28 paired L/R & midline anatomical face landmarks + exact mirror map.
2. `FaceLandmarkSculptor`: exact port of Humanoit `src/head/sculpt.js` — Cholesky Ridge solver
       (A^T W A + λ I) x = A^T W d
   over each patch's PCA Jacobian with weighted pinning (`W_pin = 2e4`), L/R symmetry mirroring,
   and 2nd-pass neighbor stabilization so untouched landmarks do not drift.
3. `PrecisionRBFLayer`: exact port of Humanoit `src/head/precision.js` — compact Wendland C2 RBF
       φ(r) = (1 - r)^4 (4r + 1)
   solved via pivoted LU with per-point radius control (6..60 mm), exact pinning, and ±20 mm safety clamp.
4. `compute_surface_smooth_delta`: anatomy-protected Taubin/Laplacian fairing preserving eyes/lips/neck seam.
5. `HUMANOIT_EXPRESSION_PRESETS`: 9 studio expression presets mapped onto 52 ARKit/MetaHuman CTRL_* curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import scipy.linalg

from .patch_blend_model import PatchBlendModel, PatchBlendState


# 9 Humanoit Expression Presets mapped cleanly onto 52 ARKit/OpenRigLogic CTRL_* GUI curves
HUMANOIT_EXPRESSION_PRESETS: Dict[str, Dict[str, float]] = {
    "neutral": {},
    "smile": {
        "CTRL_mouthSmileLeft": 0.78, "CTRL_mouthSmileRight": 0.78,
        "CTRL_cheekSquintLeft": 0.32, "CTRL_cheekSquintRight": 0.32,
        "CTRL_mouthDimpleLeft": 0.16, "CTRL_mouthDimpleRight": 0.16,
        "CTRL_mouthUpperUpLeft": 0.18, "CTRL_mouthUpperUpRight": 0.18,
        "CTRL_jawOpen": 0.10,
    },
    "laugh": {
        "CTRL_mouthSmileLeft": 0.92, "CTRL_mouthSmileRight": 0.92,
        "CTRL_eyeSquintLeft": 0.55, "CTRL_eyeSquintRight": 0.55,
        "CTRL_cheekSquintLeft": 0.62, "CTRL_cheekSquintRight": 0.62,
        "CTRL_jawOpen": 0.56,
        "CTRL_mouthUpperUpLeft": 0.42, "CTRL_mouthUpperUpRight": 0.42,
        "CTRL_mouthLowerDownLeft": 0.28, "CTRL_mouthLowerDownRight": 0.28,
    },
    "surprise": {
        "CTRL_browInnerUp": 0.82,
        "CTRL_browOuterUpLeft": 0.76, "CTRL_browOuterUpRight": 0.76,
        "CTRL_eyeWideLeft": 0.62, "CTRL_eyeWideRight": 0.62,
        "CTRL_jawOpen": 0.44, "CTRL_mouthFunnel": 0.34,
    },
    "brow_furrow": {
        "CTRL_browDownLeft": 0.85, "CTRL_browDownRight": 0.85,
        "CTRL_eyeSquintLeft": 0.28, "CTRL_eyeSquintRight": 0.28,
        "CTRL_noseSneerLeft": 0.30, "CTRL_noseSneerRight": 0.30,
    },
    "brow_query": {
        "CTRL_browOuterUpLeft": 0.85, "CTRL_browInnerUp": 0.45,
        "CTRL_browDownRight": 0.55, "CTRL_eyeWideLeft": 0.28,
        "CTRL_eyeSquintRight": 0.22, "CTRL_mouthSmileLeft": 0.24,
    },
    "concern": {
        "CTRL_browInnerUp": 0.72,
        "CTRL_browDownLeft": 0.25, "CTRL_browDownRight": 0.25,
        "CTRL_mouthFrownLeft": 0.52, "CTRL_mouthFrownRight": 0.52,
    },
    "blink": {
        "CTRL_eyeBlinkLeft": 1.0, "CTRL_eyeBlinkRight": 1.0,
        "CTRL_eyeSquintLeft": 0.14, "CTRL_eyeSquintRight": 0.14,
        "CTRL_cheekSquintLeft": 0.10, "CTRL_cheekSquintRight": 0.10,
    },
    "teeth": {
        "CTRL_mouthSmileLeft": 0.48, "CTRL_mouthSmileRight": 0.48,
        "CTRL_mouthUpperUpLeft": 0.54, "CTRL_mouthUpperUpRight": 0.54,
        "CTRL_mouthLowerDownLeft": 0.56, "CTRL_mouthLowerDownRight": 0.56,
        "CTRL_jawOpen": 0.22,
    },
}


@dataclass
class FaceLandmark:
    """Single anatomical sculpting landmark anchored to a surface vertex."""

    id: str
    label: str
    group: str
    vertex_index: int
    patch_index: int
    patch_name: str
    mirror_id: Optional[str] = None
    is_midline: bool = False
    default_radius_mm: float = 22.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "group": self.group,
            "vertex_index": int(self.vertex_index),
            "patch_index": int(self.patch_index),
            "patch_name": self.patch_name,
            "mirror_id": self.mirror_id,
            "is_midline": bool(self.is_midline),
            "default_radius_mm": float(self.default_radius_mm),
        }


def discover_face_landmarks(pm: PatchBlendModel) -> List[FaceLandmark]:
    """Auto-discover ~28 paired L/R + midline face sculpting landmarks on ANY PatchBlendModel topology."""
    if pm.archetype.body_vertex_indices is not None:
        base = pm.archetype.vertices
        landmarks = []
        for i, region in enumerate(pm.archetype.regions):
            vertex = int(pm.archetype.landmarks[region.name])
            support = base[region.vertex_indices[region.weights >= .3 * region.weights.max()]]
            radius = float(np.median(np.linalg.norm(support-base[vertex], axis=1))) * 1000
            landmarks.append(FaceLandmark(region.name, region.name, "face", vertex, i,
                                          region.name, region.symmetric_partner,
                                          region.symmetric_partner is None, radius))
        return landmarks
    J = pm.num_joints
    V = pm.num_vertices
    v0 = pm.base_packed[J:].detach().cpu().numpy().astype(np.float32)  # (V, 3)

    # Identify eyeball/inner-mouth vertices to exclude from external skin landmark picks
    exclude = np.zeros(V, dtype=bool)
    for eg in getattr(pm, "_eyeball_groups", []):
        exclude[eg["eb_idx"]] = True

    # Build vertex -> best patch index map (mirrors Humanoit `db.best[v]`)
    best_patch = np.zeros(V, dtype=np.int32)
    best_w = np.full(V, -1.0, dtype=np.float32)
    patch_map = {p.name: i for i, p in enumerate(pm.patches)}
    patch_cogs = {p.name: p.center_of_gravity.astype(np.float32) for p in pm.patches}
    for i, p in enumerate(pm.patches):
        vm = p.packed_indices >= J
        vi = p.packed_indices[vm] - J
        bw = p.blend_weights[vm]
        better = bw > best_w[vi]
        best_patch[vi[better]] = i
        best_w[vi[better]] = bw[better]

    # Precompute skin mask (external front/side face vertices, excluding eyeballs)
    valid_v = np.where(~exclude)[0]
    pts_valid = v0[valid_v]

    def _pick(target: np.ndarray, prefer_patch: Optional[str] = None, front_bias: float = 0.0) -> int:
        cand = valid_v
        if prefer_patch and prefer_patch in patch_map:
            pi = patch_map[prefer_patch]
            in_p = valid_v[best_patch[valid_v] == pi]
            if len(in_p) >= 8:
                cand = in_p
        p_c = v0[cand]
        d = np.linalg.norm(p_c - target[None, :], axis=1) - front_bias * p_c[:, 2]
        return int(cand[int(np.argmin(d))])

    # Robust anatomical reference anchors from patch COGs (works on any face scale/origin!)
    cog_nt = patch_cogs.get("nose_tip", np.array([0.0, 0.0, float(pts_valid[:, 2].max())], dtype=np.float32))
    cog_nb = patch_cogs.get("nose_bridge", cog_nt + np.array([0.0, 0.028, -0.008], dtype=np.float32))
    cog_fh = patch_cogs.get("forehead", cog_nb + np.array([0.0, 0.072, -0.015], dtype=np.float32))
    cog_el = patch_cogs.get("eye_l", cog_nb + np.array([0.034, 0.014, -0.018], dtype=np.float32))
    cog_bl = patch_cogs.get("brow_l", cog_el + np.array([0.0, 0.022, 0.006], dtype=np.float32))
    cog_cl = patch_cogs.get("cheek_l", cog_nt + np.array([0.042, -0.014, -0.025], dtype=np.float32))
    cog_earl = patch_cogs.get("ear_l", np.array([0.078, cog_nb[1] - 0.008, 0.004], dtype=np.float32))
    cog_mu = patch_cogs.get("mouth_upper", cog_nt + np.array([0.0, -0.024, -0.007], dtype=np.float32))
    cog_ml = patch_cogs.get("mouth_lower", cog_nt + np.array([0.0, -0.038, -0.012], dtype=np.float32))
    cog_jc = patch_cogs.get("jaw_chin", cog_ml + np.array([0.0, -0.038, -0.015], dtype=np.float32))

    # Scale unit normalized to face inter-eye half-width (~34 mm)
    u = max(abs(float(cog_el[0])), 0.022)

    specs_mid = [
        ("forehead_mid", "额头中心", "Forehead", cog_fh + np.array([0.0, 0.0, 0.03 * u]), "forehead", 32.0),
        ("glabella", "眉心", "Forehead", np.array([0.0, cog_bl[1] - 0.18 * u, cog_nb[2] + 0.35 * u]), "forehead", 20.0),
        ("nasal_bridge", "鼻梁", "Nose", np.array([0.0, cog_nb[1], cog_nb[2] + 0.50 * u]), "nose_bridge", 18.0),
        ("nose_tip", "鼻尖", "Nose", np.array([0.0, cog_nt[1], cog_nt[2] + 0.60 * u]), "nose_tip", 16.0),
        ("nose_base", "鼻底", "Nose", np.array([0.0, cog_nt[1] - 0.38 * u, cog_nt[2] + 0.10 * u]), "nose_tip", 16.0),
        ("upper_lip", "上唇中", "Mouth", np.array([0.0, cog_mu[1], cog_mu[2] + 0.50 * u]), "mouth_upper", 15.0),
        ("lower_lip", "下唇中", "Mouth", np.array([0.0, cog_ml[1], cog_ml[2] + 0.50 * u]), "mouth_lower", 15.0),
        ("chin_tip", "下巴尖", "Jaw", np.array([0.0, cog_jc[1] + 0.15 * u, cog_ml[2] + 0.25 * u]), "jaw_chin", 24.0),
    ]

    specs_lr = [
        ("brow_inner", "眉头", "Brows", np.array([0.55 * u, cog_bl[1] - 0.05 * u, cog_bl[2] + 0.35 * u]), "brow_l", "brow_r", 16.0),
        ("brow_arch", "眉峰", "Brows", np.array([1.12 * u, cog_bl[1] + 0.12 * u, cog_bl[2] + 0.25 * u]), "brow_l", "brow_r", 18.0),
        ("brow_tail", "眉尾", "Brows", np.array([1.58 * u, cog_bl[1] - 0.05 * u, cog_bl[2] - 0.15 * u]), "brow_l", "brow_r", 18.0),
        ("eye_inner", "内眼角", "Eyes", np.array([0.52 * u, cog_el[1] - 0.04 * u, cog_el[2] + 0.30 * u]), "eye_l", "eye_r", 13.0),
        ("eye_outer", "外眼角", "Eyes", np.array([1.40 * u, cog_el[1] + 0.02 * u, cog_el[2] + 0.05 * u]), "eye_l", "eye_r", 14.0),
        ("eye_upper", "上眼睑", "Eyes", np.array([0.98 * u, cog_el[1] + 0.24 * u, cog_el[2] + 0.35 * u]), "eye_l", "eye_r", 13.0),
        ("eye_lower", "下眼睑", "Eyes", np.array([0.98 * u, cog_el[1] - 0.22 * u, cog_el[2] + 0.32 * u]), "eye_l", "eye_r", 13.0),
        ("nostril_wing", "鼻翼", "Nose", np.array([0.52 * u, cog_nt[1] - 0.22 * u, cog_nt[2] - 0.05 * u]), "nose_tip", "nose_tip", 15.0),
        ("cheekbone", "颧骨", "Cheeks", np.array([1.65 * u, cog_el[1] - 0.72 * u, cog_cl[2] + 0.18 * u]), "cheek_l", "cheek_r", 28.0),
        ("cheek", "脸颊", "Cheeks", np.array([1.45 * u, cog_mu[1] - 0.10 * u, cog_cl[2] + 0.05 * u]), "cheek_l", "cheek_r", 28.0),
        ("mouth_corner", "嘴角", "Mouth", np.array([0.76 * u, 0.5 * (cog_mu[1] + cog_ml[1]), cog_mu[2] - 0.05 * u]), "mouth_upper", "mouth_upper", 15.0),
        ("jaw_angle", "下颌角", "Jaw", np.array([1.65 * u, cog_jc[1] + 0.45 * u, cog_jc[2] - 0.45 * u]), "jaw_chin", "jaw_chin", 30.0),
        ("ear_top", "耳尖", "Ears", np.array([cog_earl[0] + 0.20 * u, cog_earl[1] + 0.55 * u, cog_earl[2]]), "ear_l", "ear_r", 22.0),
        ("ear_lobe", "耳垂", "Ears", np.array([cog_earl[0] + 0.10 * u, cog_earl[1] - 0.65 * u, cog_earl[2] + 0.15 * u]), "ear_l", "ear_r", 20.0),
    ]

    landmarks: List[FaceLandmark] = []
    for lid, lbl, grp, pos, pref, rad in specs_mid:
        vi = _pick(pos.astype(np.float32), prefer_patch=pref, front_bias=0.05)
        pi = int(best_patch[vi])
        landmarks.append(FaceLandmark(lid, lbl, grp, vi, pi, pm.patches[pi].name, None, True, rad))

    for lid, lbl, grp, pos_l, pref_l, pref_r, rad in specs_lr:
        vi_l = _pick(pos_l.astype(np.float32), prefer_patch=pref_l, front_bias=0.04)
        p_l = v0[vi_l]
        pos_r_mir = np.array([-p_l[0], p_l[1], p_l[2]], dtype=np.float32)
        vi_r = _pick(pos_r_mir, prefer_patch=pref_r, front_bias=0.0)
        pi_l = int(best_patch[vi_l])
        pi_r = int(best_patch[vi_r])
        landmarks.append(FaceLandmark(f"{lid}_l", f"{lbl} (左)", grp, vi_l, pi_l, pm.patches[pi_l].name, f"{lid}_r", False, rad))
        landmarks.append(FaceLandmark(f"{lid}_r", f"{lbl} (右)", grp, vi_r, pi_r, pm.patches[pi_r].name, f"{lid}_l", False, rad))

    return landmarks


class FaceLandmarkSculptor:
    """Humanoit-aligned Direct Landmark Sculpt Solver (Cholesky Ridge + Pin Weights + 2nd-Pass Stabilization)."""

    def __init__(self, patch_model: PatchBlendModel):
        self.pm = patch_model
        self.landmarks: List[FaceLandmark] = discover_face_landmarks(patch_model)
        self.lm_by_id: Dict[str, FaceLandmark] = {lm.id: lm for lm in self.landmarks}
        # Precompute fast vertex -> local row lookup per patch
        J = patch_model.num_joints
        self._patch_vrow: List[Dict[int, int]] = []
        for p in patch_model.patches:
            vmap: Dict[int, int] = {}
            for r_idx, packed_i in enumerate(p.packed_indices):
                if packed_i >= J:
                    vmap[int(packed_i - J)] = int(r_idx)
            self._patch_vrow.append(vmap)

    def landmark_positions(self, vertices: np.ndarray) -> List[Dict[str, object]]:
        """Return live 3D coordinates + outward normals for all landmarks (used by viewport Markers)."""
        v = vertices.astype(np.float32)
        faces = self.pm.archetype.faces
        e1 = v[faces[:, 1]] - v[faces[:, 0]]
        e2 = v[faces[:, 2]] - v[faces[:, 0]]
        fn = np.cross(e1, e2)
        vn = np.zeros_like(v)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        out = []
        for lm in self.landmarks:
            pos = v[lm.vertex_index]
            nrm = vn[lm.vertex_index]
            d = lm.to_dict()
            d["pos"] = [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)]
            d["normal"] = [round(float(nrm[0]), 4), round(float(nrm[1]), 4), round(float(nrm[2]), 4)]
            out.append(d)
        return out

    def apply_landmark_drag(
        self,
        state: PatchBlendState,
        landmark_id: str,
        delta_xyz_m: np.ndarray,
        pinned_ids: Optional[Set[str]] = None,
        symmetric: bool = True,
        regularization: float = 0.03,
        sigma_clamp: float = 3.2,
        stabilize: bool = True,
        include_gizmo_translation: bool = True,
    ) -> PatchBlendState:
        """Solve Humanoit Cholesky Ridge `(A^T W A + λI)x = A^T W d` + 2nd-pass stabilization for a dragged landmark.

        Also distributes a small bounded fraction to the owning patch's rigid translation when `include_gizmo_translation`
        is True so large artistic edits (e.g. pulling chin down or nose tip out) remain responsive even beyond local PCA!
        """
        if landmark_id not in self.lm_by_id:
            return state
        lm = self.lm_by_id[landmark_id]
        d_raw = np.asarray(delta_xyz_m, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(d_raw)) < 1e-7:
            return state

        pins = set(pinned_ids or set())
        # Mirror pins if symmetry is active (mirrors Humanoit `sculpt.js:85`)
        if symmetric:
            for pid in list(pins):
                plm = self.lm_by_id.get(pid)
                if plm and plm.mirror_id:
                    pins.add(plm.mirror_id)

        # Build list of (landmark, delta_3d) edits
        edits: List[Tuple[FaceLandmark, np.ndarray]] = []
        if lm.is_midline and symmetric:
            d_mid = d_raw.copy()
            d_mid[0] = 0.0
            edits.append((lm, d_mid))
        else:
            edits.append((lm, d_raw))
            if symmetric and lm.mirror_id and lm.mirror_id in self.lm_by_id:
                d_mir = np.array([-d_raw[0], d_raw[1], d_raw[2]], dtype=np.float64)
                edits.append((self.lm_by_id[lm.mirror_id], d_mir))

        edited_ids = {e_lm.id for e_lm, _ in edits}
        # Group edits by owning patch
        patch_edits: Dict[int, List[Tuple[FaceLandmark, np.ndarray]]] = {}
        for e_lm, e_d in edits:
            patch_edits.setdefault(e_lm.patch_index, []).append((e_lm, e_d))

        lam = max(float(regularization), 1e-5)
        w_pin = 20000.0

        for pi, pe_list in patch_edits.items():
            patch = self.pm.patches[pi]
            M = patch.pca_modes.shape[1]
            vrow = self._patch_vrow[pi]
            if M == 0:
                continue

            # Collect rows for all landmarks inside this patch (edited + pinned + unpinned neighbors for stabilization)
            rows_A = []
            rows_d = []
            rows_w = []
            untouched_rows: List[int] = []

            edit_map = {e_lm.id: e_d for e_lm, e_d in pe_list}
            # Normalize columns by pca_stds so regularization λ acts in unit-sigma coordinates!
            stds = np.maximum(patch.pca_stds.astype(np.float64), 1e-4)  # (M,)
            scale_s = max(float(state.scales[pi]), 0.2)

            for cand_lm in self.landmarks:
                if cand_lm.vertex_index not in vrow:
                    continue
                r = vrow[cand_lm.vertex_index]
                bw = float(patch.blend_weights[r])
                if bw < 0.15:
                    continue
                # Linear Jacobian of vertex displacement w.r.t. unit-sigma PCA weights: bw * scale * B_r * std
                J_v = (bw * scale_s) * patch.pca_modes[3 * r : 3 * r + 3, :].astype(np.float64) * stds[None, :]  # (3, M)
                if cand_lm.id in edit_map:
                    rows_A.append(J_v)
                    rows_d.append(edit_map[cand_lm.id])
                    rows_w.append(1.0)
                elif cand_lm.id in pins:
                    rows_A.append(J_v)
                    rows_d.append(np.zeros(3, dtype=np.float64))
                    rows_w.append(w_pin)
                elif stabilize:
                    untouched_rows.append(len(rows_A))
                    rows_A.append(J_v)
                    rows_d.append(np.zeros(3, dtype=np.float64))
                    rows_w.append(0.35)

            if not rows_A:
                continue
            A = np.vstack(rows_A)  # (3L, M)
            d_vec = np.concatenate(rows_d, axis=0)  # (3L,)
            w_diag = np.repeat(np.asarray(rows_w, dtype=np.float64), 3)  # (3L,)

            # Scale λ by typical vertex-displacement magnitude squared (~(0.005m)^2) so default λ=0.03 matches mm scale
            lam_eff = lam * (0.004 ** 2)
            AtW = A.T * w_diag[None, :]
            H = AtW @ A + lam_eff * np.eye(M, dtype=np.float64)
            rhs = AtW @ d_vec
            try:
                c_fac, low = scipy.linalg.cho_factor(H, lower=True, check_finite=False)
                dx_sig = scipy.linalg.cho_solve((c_fac, low), rhs, check_finite=False)
            except np.linalg.LinAlgError:
                dx_sig = np.linalg.lstsq(H, rhs, rcond=None)[0]

            # Humanoit 2nd-pass Stabilization (`sculpt.js:51-62`): cancel unwanted drift on untouched landmarks
            if stabilize and untouched_rows:
                pred_all = A @ dx_sig
                d_stab = d_vec.copy()
                for u_i in untouched_rows:
                    d_stab[3 * u_i : 3 * u_i + 3] = -0.5 * pred_all[3 * u_i : 3 * u_i + 3]
                try:
                    dx_sig = scipy.linalg.cho_solve((c_fac, low), AtW @ d_stab, check_finite=False)
                except Exception:
                    pass

            # Apply clamped sigma update (preserving any pre-existing out-of-envelope baseline!)
            cur_sig = state.pca_weights[pi].astype(np.float64) / stds
            lim = np.maximum(float(sigma_clamp), np.abs(cur_sig))
            new_sig = np.clip(cur_sig + dx_sig, -lim, lim)
            state.pca_weights[pi] = (new_sig * stds).astype(np.float32)

            # Residual gizmo translation assist (only if no pinned landmark sits on this same patch)
            patch_has_pin = any(
                (clm.id in pins and clm.vertex_index in vrow and float(patch.blend_weights[vrow[clm.vertex_index]]) > 0.25)
                for clm in self.landmarks
            )
            if include_gizmo_translation and not patch_has_pin:
                # Compute how much of the requested edit delta PCA already achieved; let gizmo absorb up to 35% of residual
                e0_lm, e0_d = pe_list[0]
                r0 = vrow.get(e0_lm.vertex_index, -1)
                if r0 >= 0:
                    bw0 = float(patch.blend_weights[r0])
                    J0 = (bw0 * scale_s) * patch.pca_modes[3 * r0 : 3 * r0 + 3, :].astype(np.float64) * stds[None, :]
                    achieved = J0 @ (new_sig - cur_sig)
                    resid = e0_d - achieved
                    t_step = np.clip(resid * 0.45, -0.012, 0.012)
                    if e0_lm.is_midline and symmetric:
                        t_step[0] = 0.0
                    state.translations[pi] = np.clip(
                        state.translations[pi] + t_step.astype(np.float32), -0.028, 0.028
                    )

        return state


@dataclass
class PrecisionPoint:
    """Single compact Wendland C2 RBF surface control point (mirrors Humanoit `src/head/precision.js`)."""

    id: str
    vertex_index: int
    delta_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    radius_mm: float = 20.0
    pinned: bool = False


class PrecisionRBFLayer:
    """Compact Wendland C2 RBF displacement layer (`φ(r) = (1 - r)^4 (4r + 1)`) solved via pivoted LU."""

    def __init__(self, rest_vertices: np.ndarray, exclude_mask: Optional[np.ndarray] = None):
        self.v0 = rest_vertices.astype(np.float32)  # (V, 3) meters
        self.exclude_mask = exclude_mask if exclude_mask is not None else np.zeros(len(self.v0), dtype=bool)
        self.points: Dict[str, PrecisionPoint] = {}

    def clear(self) -> None:
        self.points.clear()

    def set_point(
        self,
        pid: str,
        vertex_index: int,
        delta_m: np.ndarray,
        radius_mm: float = 20.0,
        pinned: bool = False,
        mirror_vertex_index: Optional[int] = None,
        symmetric: bool = True,
    ) -> None:
        d = np.clip(np.asarray(delta_m, dtype=np.float32).reshape(3), -0.020, 0.020)
        rad = float(np.clip(radius_mm, 5.0, 75.0))
        if pinned:
            d = np.zeros(3, dtype=np.float32)
        self.points[pid] = PrecisionPoint(pid, int(vertex_index), d, rad, bool(pinned))
        if symmetric and mirror_vertex_index is not None and mirror_vertex_index != vertex_index:
            d_m = np.array([-d[0], d[1], d[2]], dtype=np.float32)
            self.points[f"{pid}__mir"] = PrecisionPoint(f"{pid}__mir", int(mirror_vertex_index), d_m, rad, bool(pinned))

    def evaluate_delta(self) -> np.ndarray:
        """Solve Wendland C2 RBF collocation system via pivoted LU and evaluate smooth (V, 3) vertex delta."""
        V = len(self.v0)
        if not self.points:
            return np.zeros((V, 3), dtype=np.float32)

        pts = list(self.points.values())
        N = len(pts)
        centers = np.stack([self.v0[p.vertex_index] for p in pts], axis=0).astype(np.float64)  # (N, 3)
        radii = np.asarray([p.radius_mm * 0.001 for p in pts], dtype=np.float64)  # (N,) meters
        targets = np.stack([p.delta_m for p in pts], axis=0).astype(np.float64)  # (N, 3)

        # Build N x N Wendland C2 collocation matrix: Phi[i, j] = phi(||c_i - c_j|| / R_j)
        diff_c = centers[:, None, :] - centers[None, :, :]  # (N, N, 3)
        dist_c = np.linalg.norm(diff_c, axis=2)  # (N, N)
        r_c = np.clip(dist_c / np.maximum(radii[None, :], 1e-5), 0.0, 1.0)
        Phi = ((1.0 - r_c) ** 4) * (4.0 * r_c + 1.0)
        Phi[np.arange(N), np.arange(N)] += 1e-6  # tiny diagonal guard for coincident points

        try:
            lu, piv = scipy.linalg.lu_factor(Phi, check_finite=False)
            weights = scipy.linalg.lu_solve((lu, piv), targets, check_finite=False)  # (N, 3)
        except np.linalg.LinAlgError:
            weights = np.linalg.lstsq(Phi, targets, rcond=None)[0]

        # Evaluate field on all vertices (compact support -> fast & smooth!)
        out = np.zeros((V, 3), dtype=np.float64)
        for j in range(N):
            R = radii[j]
            dv = self.v0.astype(np.float64) - centers[j][None, :]
            d = np.linalg.norm(dv, axis=1)
            hit = (d < R) & (~self.exclude_mask)
            if np.any(hit):
                rj = d[hit] / R
                phi = ((1.0 - rj) ** 4) * (4.0 * rj + 1.0)
                out[hit] += phi[:, None] * weights[j][None, :]

        # Clamp per-vertex norm to 24 mm (mirrors Humanoit `precision.js`)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        scale_c = np.where(norms > 0.024, 0.024 / np.maximum(norms, 1e-8), 1.0)
        return (out * scale_c).astype(np.float32)


def compute_face_surface_smooth_delta(
    pm: PatchBlendModel,
    current_vertices: np.ndarray,
    strength: float = 0.35,
    iterations: int = 3,
    pinned_vertex_indices: Optional[Set[int]] = None,
) -> np.ndarray:
    """Anatomy-protected Taubin surface fairing delta (protects eyeballs, lip seal, eyelids, neck seam, and pins)."""
    if strength <= 1e-5 or iterations <= 0:
        return np.zeros_like(current_vertices, dtype=np.float32)

    V = pm.num_vertices
    v = current_vertices.astype(np.float32, copy=True)
    v_start = v.copy()

    # Protection mask: 0 on eyeballs, neck patch boundary, lip/eye-opening seam, and pinned landmarks!
    protect = np.ones(V, dtype=np.float32)
    for eg in getattr(pm, "_eyeball_groups", []):
        protect[eg["eb_idx"]] = 0.0
        if "lid_idx" in eg and len(eg["lid_idx"]):
            protect[eg["lid_idx"]] *= 0.15
    # Protect neck seam & inner mouth opening
    J = pm.num_joints
    for p in pm.patches:
        if p.name in ("neck", "mouth_upper", "mouth_lower"):
            vm = p.packed_indices >= J
            vi = p.packed_indices[vm] - J
            bw = p.blend_weights[vm]
            factor = 0.05 if p.name == "neck" else 0.25
            protect[vi] *= (1.0 - (1.0 - factor) * np.clip(bw, 0.0, 1.0))
    if pinned_vertex_indices:
        for pv in pinned_vertex_indices:
            if 0 <= pv < V:
                protect[pv] = 0.0

    src = pm.nbr_src.detach().cpu().numpy()
    dst = pm.nbr_dst.detach().cpu().numpy()
    inv_deg = pm.nbr_inv_deg.detach().cpu().numpy()

    lam = float(np.clip(strength, 0.0, 1.0)) * 0.45
    mu = -lam * 1.04  # Taubin inflation pass prevents volume shrinkage!

    for _ in range(int(iterations)):
        for step_k in (lam, mu):
            avg = np.zeros_like(v)
            np.add.at(avg, dst, v[src])
            avg *= inv_deg[:, None]
            v = v + (step_k * protect)[:, None] * (avg - v)

    delta = np.clip(v - v_start, -0.004, 0.004)  # Humanoit maxRelaxMm ~3-4 mm safety cap
    return delta.astype(np.float32)
