"""Industrial CharacterEditor v2: Unified Body + Face sculpting, semantics, skeleton proportions, skinning modes, and 52-FACS RigLogic diagnostics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ..anim_driver.curve_retargeter import CurveRetargeter
from ..conformer.alignment import ConformReport
from ..conformer.body_conformer import BodyConformer, BodyConformConfig
from ..conformer.face_conformer import FaceConformer, FaceConformConfig
from ..core.body_extensions import (
    BodySculptExtensions,
    blend_weights_circle,
    compute_aist_survey_metrics,
    compute_variable_measurement_ranges,
    format_measurements_csv,
)
from ..core.body_model import BodyModel, BodyState
from ..core.face_sculpt import (
    HUMANOIT_EXPRESSION_PRESETS,
    FaceLandmarkSculptor,
    PrecisionRBFLayer,
    compute_face_surface_smooth_delta,
)
from ..core.patch_blend_model import PatchBlendState
from ..core.rig_logic import OpenRigLogic
from ..core.skinning import compute_bind_matrices
from ..core.teeth import TeethProperties, build_anatomical_teeth_for_head, deform_teeth_vertices
from ..trainer.train_face import TrainedFacePackage


class CharacterEditor:
    """High-level UE-free industrial sculpting, rigging, and diagnostic controller."""

    def __init__(
        self,
        body_model: Optional[BodyModel] = None,
        face_package: Optional[TrainedFacePackage] = None,
        creature_package: Optional[TrainedFacePackage] = None,
        creature_retargeter: Optional[CurveRetargeter] = None,
    ):
        self.body_model = body_model
        self.face_package = face_package
        self.creature_package = creature_package
        self.creature_retargeter = creature_retargeter
        self.body_state: Optional[BodyState] = body_model.create_state() if body_model else None
        self.face_state: Optional[PatchBlendState] = (
            face_package.patch_model.create_state() if face_package else None
        )
        self.creature_state: Optional[PatchBlendState] = (
            creature_package.patch_model.create_state() if creature_package else None
        )
        self.body_presets: Dict[str, BodyState] = {}
        self.face_presets: Dict[str, PatchBlendState] = {}
        self.body_undo_stack: List[BodyState] = []
        self.face_undo_stack: List[Tuple[PatchBlendState, Dict[str, Tuple[int, np.ndarray, float, bool]], float]] = []
        self._body_neutral_measurements: Dict[str, float] = {}
        self._body_vertex_region: Optional[List[str]] = None
        if body_model is not None and self.body_state is not None:
            ev0 = body_model.evaluate_fast_interactive(self.body_state, evaluate_pose=False, compute_measurements=True)
            self._body_neutral_measurements = dict(ev0["measurements"])
            # Precompute fast vertex -> strongest anatomical region lookup for `I` Control Finder!
            V_b = body_model.archetype.num_vertices
            best_r = np.zeros(V_b, dtype=np.int32)
            best_w = np.full(V_b, -1.0, dtype=np.float32)
            rnames_b = [r.name for r in body_model.archetype.regions]
            for ri, reg in enumerate(body_model.archetype.regions):
                vi = reg.vertex_indices
                bw = reg.weights
                better = bw > best_w[vi]
                best_r[vi[better]] = ri
                best_w[vi[better]] = bw[better]
            self._body_vertex_region = [rnames_b[int(i)] for i in best_r] if rnames_b else ["body"] * V_b
            self._init_default_body_donors()

        # Creature (Non-Humanoid) runtime state — shares exact same PatchBlendModel & OpenRigLogic engine!
        self.creature_semantics: Dict[str, float] = (
            creature_package.semantic_map.default_semantics()
            if (creature_package and creature_package.semantic_map)
            else {}
        )
        self.active_creature_curves: Dict[str, float] = {}
        self.creature_joint_gain: float = 1.0
        self.creature_bs_gain: float = 1.0
        self.creature_psd_gain: float = 1.0
        self._cached_creature_rig: Optional[OpenRigLogic] = None
        self._cached_creature_accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # Face v2 runtime modal controls
        self.face_semantics: Dict[str, float] = (
            face_package.semantic_map.default_semantics()
            if (face_package and face_package.semantic_map)
            else {}
        )
        self.active_face_curves: Dict[str, float] = {}
        self.face_region_expr_gains: Dict[str, float] = (
            {er.name: 1.0 for er in face_package.patch_model.archetype.expression_regions}
            if face_package
            else {}
        )
        self.face_skin_mode_deltas: Optional[np.ndarray] = (
            np.zeros(face_package.face_skin_pca.total_modes, dtype=np.float32)
            if (face_package and face_package.face_skin_pca)
            else None
        )
        self.face_joint_gain: float = 1.0
        self.face_bs_gain: float = 1.0
        self.face_psd_gain: float = 1.0
        self._cached_face_rig: Optional[OpenRigLogic] = None
        self._cached_accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # MetaHuman-aligned Teeth Sculpting State (strictly part of Neutral Identity!)
        self.teeth_props: TeethProperties = TeethProperties()
        self.teeth_preview_jaw_open: float = 0.0  # transient preview ONLY while sculpting teeth!
        self._teeth_base: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._teeth_mouth_ref: Optional[np.ndarray] = None
        self._attachment = None
        if face_package is not None and body_model is not None:
            head = face_package.patch_model.archetype
            if head.body_vertex_indices is not None:
                a = body_model.archetype
                ids = head.body_vertex_indices
                if (a.character_type != head.character_type or a.up_axis != head.up_axis
                        or ids.max() >= a.num_vertices or ids.min() < 0
                        or not np.array_equal(ids[head.faces], a.faces[np.isin(a.faces, ids).all(1)])):
                    raise ValueError("Incompatible head and body topologies")
                self._attachment = head
                self._attached_neutral = face_package.patch_model.evaluate_state(self.face_state)[1].copy()
                self._attached_joints = [a.skeleton.joint_names.index(n) for n in head.skeleton.joint_names]
        if (face_package is not None and face_package.patch_model.archetype.character_type == "humanoid"
                and face_package.patch_model.archetype.body_vertex_indices is None):
            arch = face_package.patch_model.archetype
            bp_np = face_package.patch_model.base_packed.detach().cpu().numpy()
            base_j = bp_np[: arch.skeleton.num_joints]
            base_v = bp_np[arch.skeleton.num_joints :]
            self._teeth_base = build_anatomical_teeth_for_head(base_v, base_j, arch.skeleton.joint_names)
            jnames = arch.skeleton.joint_names
            self._head_joint_idx = jnames.index("head") if "head" in jnames else 0
            self._jaw_joint_idx = jnames.index("jaw") if "jaw" in jnames else self._head_joint_idx
            self._base_head_pos = base_j[self._head_joint_idx].copy()
            self._base_jaw_pos = base_j[self._jaw_joint_idx].copy()
            # Mouth landmark reference (lips) for neutral face sculpt tracking
            lip_ids = [i for i, n in enumerate(jnames) if "oris" in n.lower()]
            self._lip_joint_indices = lip_ids if lip_ids else [self._jaw_joint_idx]
            self._base_mouth_center = base_j[self._lip_joint_indices].mean(axis=0).copy()

        # Humanoit-aligned Direct Face Sculpting (Landmarks + Cholesky Ridge + Wendland C2 RBF + Fairing + 3-Way Blend)
        self.face_sculptor: Optional[FaceLandmarkSculptor] = None
        self.face_precision_rbf: Optional[PrecisionRBFLayer] = None
        self.face_pinned_landmarks: set = set()
        self.face_smooth_strength: float = 0.0
        self._face_blend_base: Optional[PatchBlendState] = None
        if face_package is not None:
            pm = face_package.patch_model
            self.face_sculptor = FaceLandmarkSculptor(pm)
            v0_f = pm.base_packed[pm.num_joints :].detach().cpu().numpy().astype(np.float32)
            excl = np.zeros(len(v0_f), dtype=bool)
            for eg in getattr(pm, "_eyeball_groups", []):
                excl[eg["eb_idx"]] = True
            self.face_precision_rbf = PrecisionRBFLayer(v0_f, exclude_mask=excl)
            self._init_default_face_donors()

    def _init_default_body_donors(self) -> None:
        """Synthesize 3 distinct built-in donor archetypes (`Petite`, `Athletic`, `Curvy`) for the 3-way circular blend pad."""
        assert self.body_model is not None
        bm = self.body_model
        donor_targets = {
            "Petite":   {"Height": 1.56, "Fat": 0.25, "Masculine/Feminine": 0.85, "Muscularity": 0.35},
            "Athletic": {"Height": 1.84, "Fat": 0.18, "Masculine/Feminine": 0.12, "Muscularity": 0.92},
            "Curvy":    {"Height": 1.68, "Fat": 0.82, "Masculine/Feminine": 0.82, "Muscularity": 0.30},
        }
        meas_names = {m.name for m in bm.archetype.measurements}
        for dname, tgts in donor_targets.items():
            st = bm.create_state()
            valid = {k: v for k, v in tgts.items() if k in meas_names}
            if valid:
                st.measurement_targets = valid
                bm.solve_measurements(st, steps=3, return_measurements=False)
                st.measurement_targets = {}
            elif bm.num_global_modes >= 3:
                idx = {"Petite": 0, "Athletic": 1, "Curvy": 2}[dname]
                st.global_coeffs[idx] = 1.6 * float(bm.global_stds[idx])
            self.body_presets[dname] = st

    def _init_default_face_donors(self) -> None:
        """Synthesize 3 distinct built-in face donor archetypes (`Soft`, `Angular`, `Broad`) for 3-way circular blending."""
        assert self.face_package is not None
        pm = self.face_package.patch_model
        specs = {
            "Soft":    (+1.4, -0.7, 0.96, [0.0, +0.002, 0.0]),
            "Angular": (-1.5, +1.1, 1.03, [0.0, -0.002, +0.002]),
            "Broad":   (+0.8, +1.6, 1.06, [0.0, -0.001, -0.001]),
        }
        for dname, (s0, s1, sc_jaw, t_shift) in specs.items():
            st = pm.create_state()
            for pi, p in enumerate(pm.patches):
                M = p.pca_modes.shape[1]
                if M >= 1:
                    st.pca_weights[pi][0] = float(s0) * float(p.pca_stds[0])
                if M >= 2:
                    st.pca_weights[pi][1] = float(s1) * float(p.pca_stds[1])
                if p.name in ("jaw_chin", "cheek_l", "cheek_r"):
                    st.scales[pi] = float(sc_jaw)
                if p.name in ("nose_tip", "chin", "jaw_chin"):
                    st.translations[pi] = np.asarray(t_shift, dtype=np.float32)
            self.face_presets[dname] = st

    def push_body_undo(self) -> None:
        if self.body_state is not None:
            self.body_undo_stack.append(self.body_state.clone())
            if len(self.body_undo_stack) > 40:
                self.body_undo_stack.pop(0)

    def undo_body(self) -> bool:
        if not self.body_undo_stack:
            return False
        self.body_state = self.body_undo_stack.pop()
        return True

    def set_body_sculpt_extensions(self, values: Dict[str, float]) -> None:
        assert self.body_state is not None
        self.body_state.sculpt_ext.update(values)

    def set_body_fat_mode(self, mode: str) -> None:
        assert self.body_state is not None
        self.body_state.fat_mode = "creator" if str(mode).lower() == "creator" else "stable"

    def get_body_variable_ranges(
        self,
        scale_by_height: bool = True,
        unlock: bool = False,
        unlock_multiplier: float = 2.5,
    ) -> Dict[str, Dict[str, float]]:
        assert self.body_model is not None and self.body_state is not None
        reference = self.body_model.archetype.scale_measurement
        cur_h = float(self.body_state.measurement_targets.get(reference or "Height", 0.0))
        if cur_h <= 0.1:
            ev = self.body_model.evaluate_fast_interactive(self.body_state, evaluate_pose=False, compute_measurements=True)
            cur_h = float(ev["measurements"].get(reference or "Height", 1.72))
        return compute_variable_measurement_ranges(
            self.body_model.archetype.measurements,
            current_height_m=cur_h,
            neutral_measurements=self._body_neutral_measurements,
            scale_by_height=scale_by_height,
            unlock=unlock,
            unlock_multiplier=unlock_multiplier,
            uniform_scale=self.body_state.uniform_scale,
            scale_measurement=reference,
        )

    def get_body_fitted_measurements(self) -> Dict[str, float]:
        """Return pre-sculpt fitted measurements (before post-fit Proportions/Breasts/Glutes) for dual UI readout."""
        assert self.body_model is not None and self.body_state is not None
        if self.body_state.sculpt_ext.is_identity():
            return self.body_model.evaluate_fast_interactive(self.body_state, evaluate_pose=False, compute_measurements=True)["measurements"]
        st_fit = self.body_state.clone()
        st_fit.sculpt_ext = BodySculptExtensions()
        return self.body_model.evaluate_fast_interactive(st_fit, evaluate_pose=False, compute_measurements=True)["measurements"]

    def get_body_aist_survey(self) -> Dict[str, float]:
        assert self.body_model is not None and self.body_state is not None
        ev = self.body_model.evaluate_fast_interactive(self.body_state, evaluate_pose=False, compute_measurements=False)
        return compute_aist_survey_metrics(
            ev["vertices"],
            self.body_model.archetype.faces,
            ev["world_joints"],
            self.body_model.archetype.skeleton.joint_names,
        )

    def export_body_measurements_csv(self, scale_by_height: bool = True, unlock: bool = False) -> str:
        assert self.body_model is not None and self.body_state is not None
        fitted = self.get_body_fitted_measurements()
        ev = self.body_model.evaluate_fast_interactive(self.body_state, evaluate_pose=False, compute_measurements=True)
        ranges = self.get_body_variable_ranges(scale_by_height=scale_by_height, unlock=unlock)
        return format_measurements_csv(
            self.body_model.archetype.measurements,
            fitted_measurements=fitted,
            sculpted_measurements=ev["measurements"],
            pinned_targets=self.body_state.measurement_targets,
            variable_ranges=ranges,
        )

    def pick_body_region_at_vertex(self, vertex_idx: int) -> str:
        if self._body_vertex_region and 0 <= vertex_idx < len(self._body_vertex_region):
            return self._body_vertex_region[vertex_idx]
        return "spine_03"

    def blend_body_circle(
        self,
        x: float,
        y: float,
        region: str = "whole",
        attribute: str = "both",
        symmetric: bool = True,
    ) -> Tuple[float, float, float]:
        """Humanoit 3-donor circular blend pad (Petite / Athletic / Curvy) across whole body or a specific region."""
        assert self.body_model is not None and self.body_state is not None
        w0, w1, w2 = blend_weights_circle(x, y)
        donor_names = ["Petite", "Athletic", "Curvy"]
        weights = [w0, w1, w2]
        bm = self.body_model
        attr = attribute.lower()

        if region == "whole":
            g = np.zeros_like(self.body_state.global_coeffs)
            rj = {k: np.zeros_like(v) for k, v in self.body_state.regional_joint_coeffs.items()}
            rs = {k: np.zeros_like(v) for k, v in self.body_state.regional_coeffs.items()}
            for dn, w in zip(donor_names, weights):
                if w <= 1e-6 or dn not in self.body_presets:
                    continue
                ps = self.body_presets[dn]
                g += w * ps.global_coeffs
                for k in rj:
                    if k in ps.regional_joint_coeffs:
                        rj[k] += w * ps.regional_joint_coeffs[k]
                for k in rs:
                    if k in ps.regional_coeffs:
                        rs[k] += w * ps.regional_coeffs[k]
            self.body_state.global_coeffs = g
            if attr in ("both", "skeleton"):
                self.body_state.regional_joint_coeffs = rj
            if attr in ("both", "shape"):
                self.body_state.regional_coeffs = rs
        else:
            target_regs = [region]
            if symmetric:
                rmap = {r.name: r for r in bm.archetype.regions}
                partner = rmap[region].symmetric_partner if region in rmap else None
                if partner and partner != region:
                    target_regs.append(partner)
            for rk in target_regs:
                if attr in ("both", "shape") and rk in self.body_state.regional_coeffs:
                    acc = np.zeros_like(self.body_state.regional_coeffs[rk])
                    for dn, w in zip(donor_names, weights):
                        if w > 1e-6 and dn in self.body_presets:
                            # Project donor's effective raw for this region!
                            raw_d = bm.compose_raw_controls_np(self.body_presets[dn])[0]
                            s_ids = bm.shape_pca_controls.get(rk, [])
                            if s_ids:
                                acc += w * raw_d[s_ids]
                    self.body_state.regional_coeffs[rk] = acc
                if attr in ("both", "skeleton") and rk in self.body_state.regional_joint_coeffs:
                    accj = np.zeros_like(self.body_state.regional_joint_coeffs[rk])
                    for dn, w in zip(donor_names, weights):
                        if w > 1e-6 and dn in self.body_presets:
                            raw_d = bm.compose_raw_controls_np(self.body_presets[dn])[0]
                            j_ids = bm.skeleton_pca_controls.get(rk, [])
                            if j_ids:
                                accj += w * raw_d[j_ids]
                    self.body_state.regional_joint_coeffs[rk] = accj
        return (w0, w1, w2)

    def push_face_undo(self) -> None:
        if self.face_state is not None:
            rbf_snap = (
                {k: (p.vertex_index, p.delta_m.copy(), p.radius_mm, p.pinned) for k, p in self.face_precision_rbf.points.items()}
                if self.face_precision_rbf is not None
                else {}
            )
            self.face_undo_stack.append((self.face_state.clone(), rbf_snap, float(self.face_smooth_strength)))
            if len(self.face_undo_stack) > 40:
                self.face_undo_stack.pop(0)

    def undo_face(self) -> bool:
        if not self.face_undo_stack:
            return False
        st, rbf_snap, sm_val = self.face_undo_stack.pop()
        self.face_state = st
        self.face_smooth_strength = sm_val
        if self.face_precision_rbf is not None:
            self.face_precision_rbf.clear()
            for pid, (vi, dm, rad, pin) in rbf_snap.items():
                self.face_precision_rbf.set_point(pid, vi, dm, rad, pinned=pin, symmetric=False)
        self._cached_face_rig = None
        return True

    def _recompute_face_vertex_deltas(self) -> None:
        """Combine Precision Wendland C2 RBF delta + anatomy-protected Surface Smoothing delta into `face_state.vertex_deltas`."""
        assert self.face_package is not None and self.face_state is not None
        pm = self.face_package.patch_model
        V = pm.num_vertices
        total_delta = np.zeros((V, 3), dtype=np.float32)
        if self.face_precision_rbf is not None and self.face_precision_rbf.points:
            total_delta += self.face_precision_rbf.evaluate_delta()
        if self.face_smooth_strength > 1e-4:
            # Evaluate pre-smooth neutral surface (PCA + Gizmos + Precision RBF)
            st_tmp = self.face_state.clone()
            st_tmp.vertex_deltas = total_delta if float(np.abs(total_delta).max()) > 1e-7 else None
            _, v_cur = pm.evaluate_state(st_tmp)
            pin_vi = {
                self.face_sculptor.lm_by_id[pid].vertex_index
                for pid in self.face_pinned_landmarks
                if self.face_sculptor and pid in self.face_sculptor.lm_by_id
            }
            total_delta += compute_face_surface_smooth_delta(
                pm, v_cur, strength=self.face_smooth_strength, iterations=4, pinned_vertex_indices=pin_vi
            )
        self.face_state.vertex_deltas = total_delta if float(np.abs(total_delta).max()) > 1e-7 else None
        self.face_state.vertex_delta_scale = 1.0
        self._cached_face_rig = None

    def get_face_landmarks(self) -> List[Dict[str, object]]:
        if self.face_sculptor is None or self.face_package is None or self.face_state is None:
            return []
        neutral_v = self.evaluate_face(with_expressions=False)["vertices"]
        lms = self.face_sculptor.landmark_positions(neutral_v)
        for lm in lms:
            lm["pinned"] = lm["id"] in self.face_pinned_landmarks
        return lms

    def toggle_face_landmark_pin(self, landmark_id: str, symmetric: bool = True) -> List[str]:
        if self.face_sculptor is None or landmark_id not in self.face_sculptor.lm_by_id:
            return sorted(self.face_pinned_landmarks)
        lm = self.face_sculptor.lm_by_id[landmark_id]
        was_pinned = landmark_id in self.face_pinned_landmarks
        targets = [landmark_id]
        if symmetric and lm.mirror_id:
            targets.append(lm.mirror_id)
        for tid in targets:
            if was_pinned:
                self.face_pinned_landmarks.discard(tid)
                if self.face_precision_rbf is not None:
                    self.face_precision_rbf.points.pop(f"pin_{tid}", None)
            else:
                self.face_pinned_landmarks.add(tid)
                if self.face_precision_rbf is not None and self.face_precision_rbf.points:
                    tlm = self.face_sculptor.lm_by_id[tid]
                    self.face_precision_rbf.set_point(f"pin_{tid}", tlm.vertex_index, np.zeros(3), tlm.default_radius_mm, pinned=True, symmetric=False)
        if self.face_precision_rbf is not None and self.face_precision_rbf.points:
            self._recompute_face_vertex_deltas()
        return sorted(self.face_pinned_landmarks)

    def drag_face_landmark(
        self,
        landmark_id: str,
        delta_xyz_m: List[float],
        mode: str = "sculpt",
        symmetric: bool = True,
        regularization: float = 0.03,
        radius_mm: Optional[float] = None,
    ) -> None:
        """Apply direct 3D landmark drag in either `sculpt` (Patch PCA Cholesky Ridge) or `precision` (Wendland C2 RBF)."""
        assert self.face_sculptor is not None and self.face_state is not None
        if landmark_id not in self.face_sculptor.lm_by_id:
            return
        lm = self.face_sculptor.lm_by_id[landmark_id]
        d_vec = np.asarray(delta_xyz_m, dtype=np.float32).reshape(3)
        if mode == "precision" and self.face_precision_rbf is not None:
            rad = float(radius_mm) if radius_mm is not None else lm.default_radius_mm
            # Accumulate onto existing precision point delta
            prev = self.face_precision_rbf.points.get(landmark_id)
            cur_d = prev.delta_m.copy() if prev is not None else np.zeros(3, dtype=np.float32)
            new_d = cur_d + d_vec
            if lm.is_midline and symmetric:
                new_d[0] = 0.0
            mir_vi = self.face_sculptor.lm_by_id[lm.mirror_id].vertex_index if (lm.mirror_id and lm.mirror_id in self.face_sculptor.lm_by_id) else None
            self.face_precision_rbf.set_point(
                landmark_id, lm.vertex_index, new_d, radius_mm=rad, pinned=False,
                mirror_vertex_index=mir_vi, symmetric=symmetric,
            )
            # Ensure pinned landmarks also enforce exact zero in RBF layer!
            for pid in self.face_pinned_landmarks:
                if pid in self.face_sculptor.lm_by_id and pid != landmark_id:
                    plm = self.face_sculptor.lm_by_id[pid]
                    self.face_precision_rbf.set_point(f"pin_{pid}", plm.vertex_index, np.zeros(3), plm.default_radius_mm, pinned=True, symmetric=False)
            self._recompute_face_vertex_deltas()
        else:
            self.face_sculptor.apply_landmark_drag(
                self.face_state,
                landmark_id=landmark_id,
                delta_xyz_m=d_vec,
                pinned_ids=self.face_pinned_landmarks,
                symmetric=symmetric,
                regularization=regularization,
                stabilize=True,
            )
            self._cached_face_rig = None

    def set_face_surface_smooth(self, strength: float) -> None:
        self.face_smooth_strength = float(np.clip(strength, 0.0, 1.0))
        self._recompute_face_vertex_deltas()

    def clear_face_precision(self) -> None:
        if self.face_precision_rbf is not None:
            self.face_precision_rbf.clear()
        self.face_smooth_strength = 0.0
        self._recompute_face_vertex_deltas()

    def blend_face_circle(
        self,
        x: float,
        y: float,
        patch_name: str = "global",
        blend_mode: str = "both",
        symmetric: bool = True,
    ) -> Tuple[float, float, float]:
        """Humanoit 3-donor circular face blend pad (`Soft` / `Angular` / `Broad`) in `both`/`features`/`proportions` mode."""
        assert self.face_package is not None and self.face_state is not None
        pm = self.face_package.patch_model
        w0, w1, w2 = blend_weights_circle(x, y)
        donor_names = ["Soft", "Angular", "Broad"]
        weights = [w0, w1, w2]
        bm = blend_mode.lower()

        if patch_name == "global":
            patch_indices = [i for i, p in enumerate(pm.patches) if p.name != "neck"]
        elif patch_name in pm.patch_names:
            pi = pm.patch_names.index(patch_name)
            patch_indices = [pi]
            if symmetric and pm.patches[pi].symmetric_partner in pm.patch_names:
                p2 = pm.patch_names.index(pm.patches[pi].symmetric_partner)
                if p2 != pi:
                    patch_indices.append(p2)
        else:
            patch_indices = []

        w_sum = w0 + w1 + w2
        w_base = max(0.0, 1.0 - w_sum)
        for pi in patch_indices:
            if bm in ("both", "features"):
                acc_w = np.zeros_like(self.face_state.pca_weights[pi])
                for dn, w in zip(donor_names, weights):
                    if w > 1e-6 and dn in self.face_presets:
                        acc_w += w * self.face_presets[dn].pca_weights[pi]
                self.face_state.pca_weights[pi] = acc_w
            if bm in ("both", "proportions"):
                acc_s = w_base * 1.0
                acc_t = np.zeros(3, dtype=np.float32)
                for dn, w in zip(donor_names, weights):
                    if w > 1e-6 and dn in self.face_presets:
                        acc_s += w * float(self.face_presets[dn].scales[pi])
                        acc_t += w * self.face_presets[dn].translations[pi]
                self.face_state.scales[pi] = float(acc_s)
                self.face_state.translations[pi] = acc_t
        self._cached_face_rig = None
        return (w0, w1, w2)

    def apply_face_expression_preset(self, preset_name: str) -> Dict[str, float]:
        assert self.face_package is not None
        valid_names = set(self.face_package.base_rig.schema.gui_control_names)
        raw_preset = HUMANOIT_EXPRESSION_PRESETS.get(preset_name.lower(), {})
        curves = {k: 0.0 for k in valid_names}
        for k, v in raw_preset.items():
            if k in valid_names:
                curves[k] = float(v)
        self.active_face_curves = curves
        return curves

    # ------------------------------------------------------------------
    # Body v2: Semantics, Global PCA, 19-Region Shape, Skeleton Proportions, Skinning & RBF
    # ------------------------------------------------------------------
    def set_body_semantics(self, updates: Dict[str, float]) -> None:
        assert self.body_model is not None and self.body_state is not None
        self.body_model.apply_semantics_to_state(self.body_state, updates)

    def set_body_global_slider(self, mode_idx: int, sigma_value: float) -> None:
        assert self.body_model is not None and self.body_state is not None
        std = float(self.body_model.global_stds[mode_idx])
        self.body_state.global_coeffs[mode_idx] = float(sigma_value) * max(std, 1e-4)

    def set_body_regional_slider(self, region_name: str, mode_idx: int, sigma_value: float, symmetric: bool = True) -> None:
        assert self.body_model is not None and self.body_state is not None
        if region_name not in self.body_state.regional_coeffs:
            return
        stds = self.body_model.regional_stds[region_name]
        if mode_idx < len(stds):
            self.body_state.regional_coeffs[region_name][mode_idx] = float(sigma_value) * max(float(stds[mode_idx]), 1e-4)
        if symmetric:
            reg_map = {r.name: r for r in self.body_model.archetype.regions}
            partner = reg_map[region_name].symmetric_partner if region_name in reg_map else None
            if partner and partner in self.body_state.regional_coeffs and partner != region_name:
                p_stds = self.body_model.regional_stds[partner]
                if mode_idx < len(p_stds):
                    self.body_state.regional_coeffs[partner][mode_idx] = float(sigma_value) * max(float(p_stds[mode_idx]), 1e-4)

    def set_body_regional_joint_slider(self, region_name: str, mode_idx: int, sigma_value: float, symmetric: bool = True) -> None:
        """Drive MetaHuman local_joint_<region>_<k> Skeleton PCA (mode 0 = bone length proportion!)."""
        assert self.body_model is not None and self.body_state is not None
        if region_name not in self.body_state.regional_joint_coeffs:
            return
        stds = self.body_model.regional_joint_stds.get(region_name, np.zeros((0,), dtype=np.float32))
        if mode_idx < len(stds):
            self.body_state.regional_joint_coeffs[region_name][mode_idx] = float(sigma_value) * max(float(stds[mode_idx]), 1e-4)
        if symmetric:
            reg_map = {r.name: r for r in self.body_model.archetype.regions}
            partner = reg_map[region_name].symmetric_partner if region_name in reg_map else None
            if partner and partner in self.body_state.regional_joint_coeffs and partner != region_name:
                p_stds = self.body_model.regional_joint_stds.get(partner, np.zeros((0,), dtype=np.float32))
                if mode_idx < len(p_stds):
                    self.body_state.regional_joint_coeffs[partner][mode_idx] = float(sigma_value) * max(float(p_stds[mode_idx]), 1e-4)

    def set_body_attribute(self, attribute: str) -> None:
        assert self.body_state is not None
        self.body_state.body_attribute = attribute if attribute in ("both", "skeleton", "shape") else "both"

    def set_body_skeleton_proportions(self, updates: Dict[str, float]) -> None:
        assert self.body_state is not None
        for k, v in updates.items():
            self.body_state.skeleton_proportion_scales[k] = float(v)

    def set_body_skin_mode_deltas(self, deltas: List[float]) -> None:
        assert self.body_model is not None and self.body_state is not None
        if self.body_model.skin_pca is None:
            return
        arr = np.zeros(self.body_model.skin_pca.total_modes, dtype=np.float32)
        n = min(len(deltas), len(arr))
        arr[:n] = np.asarray(deltas[:n], dtype=np.float32)
        self.body_state.skin_mode_deltas = arr

    def set_body_measurement_targets(
        self,
        targets: Dict[str, float],
        solve: bool = True,
        replace: bool = False,
        steps: int = 3,
        return_measurements: bool = True,
    ) -> Dict[str, float]:
        assert self.body_model is not None and self.body_state is not None
        if replace:
            self.body_state.measurement_targets = {k: float(v) for k, v in targets.items()}
        else:
            self.body_state.measurement_targets.update({k: float(v) for k, v in targets.items()})
        state = self.linked_body_state()
        if solve:
            measurements = self.body_model.solve_measurements(
                state,
                steps=steps,
                return_measurements=return_measurements,
            )
            if state is not self.body_state:
                # Persist the fitted controls only. The head delta is composed once per evaluation.
                self.body_model.gui_vector_to_state(self.body_state, self.body_model.state_to_gui_vector(state))
                self.body_state.uniform_scale = state.uniform_scale
                self.body_state.semantic_values = state.semantic_values
            return measurements
        if not return_measurements:
            return {}
        return self.body_model.evaluate_fast_interactive(state, evaluate_pose=False)["measurements"]

    def blend_body_presets(self, weights: Dict[str, float]) -> None:
        assert self.body_model is not None and self.body_state is not None
        total = sum(weights.values())
        if total <= 1e-8:
            return
        g = np.zeros_like(self.body_state.global_coeffs)
        r = {k: np.zeros_like(v) for k, v in self.body_state.regional_coeffs.items()}
        sc = 0.0
        for pname, w in weights.items():
            if pname not in self.body_presets:
                continue
            alpha = w / total
            ps = self.body_presets[pname]
            g += alpha * ps.global_coeffs
            sc += alpha * ps.uniform_scale
            for rk in r:
                if rk in ps.regional_coeffs:
                    r[rk] += alpha * ps.regional_coeffs[rk]
        self.body_state.global_coeffs = g
        self.body_state.regional_coeffs = r
        self.body_state.uniform_scale = float(sc)

    def conform_body(
        self,
        target_vertices: np.ndarray,
        target_faces: Optional[np.ndarray] = None,
        target_landmarks: Optional[Dict[str, np.ndarray]] = None,
        same_topology: bool = False,
        config: Optional[BodyConformConfig] = None,
    ) -> ConformReport:
        assert self.body_model is not None
        conformer = BodyConformer(self.body_model, config=config)
        self.body_state, report = conformer.conform(
            target_vertices, target_faces=target_faces, target_landmarks=target_landmarks, same_topology=same_topology
        )
        return report

    def linked_body_state(self) -> BodyState:
        """Apply only edited head offsets. Re-evaluation never accumulates them on the body."""
        state = self.body_state
        head = self._attachment
        if head is None:
            return state
        _, edited = self.face_package.patch_model.evaluate_state(self.face_state)
        delta = (edited - self._attached_neutral) * head.attachment_weights[:, None]
        if not np.any(delta):
            return state
        result = state.clone()
        if result.vertex_deltas is None:
            result.vertex_deltas = np.zeros_like(self.body_model.archetype.vertices)
        else:
            result.vertex_deltas = state.vertex_deltas * state.vertex_delta_scale
        result.vertex_deltas[head.body_vertex_indices] += delta
        result.vertex_delta_scale = 1.
        return result

    def _animate_head(self, result):
        if self._attachment is None or not any(self.active_face_curves.values()):
            return result
        driver = self.face_package.facial_transfer
        if driver is not None:
            ids = self._attachment.body_vertex_indices
            sc = self.body_state.uniform_scale
            v = result["vertices"][ids] / sc
            u = driver.evaluate(self._attachment, v, self.active_face_curves)
            result["vertices"] = result["vertices"].copy()
            result["vertices"][ids] += sc * self._attachment.attachment_weights[:, None] * (u-v)
        return result

    def evaluate_body_fast(self, evaluate_pose: bool = True) -> Dict[str, object]:
        assert self.body_model is not None and self.body_state is not None
        result = self.body_model.evaluate_fast_interactive(self.linked_body_state(), evaluate_pose=evaluate_pose)
        return self._animate_head(result)

    def evaluate_body(self, evaluate_pose: bool = True) -> Dict[str, object]:
        assert self.body_model is not None and self.body_state is not None
        result = self.body_model.evaluate_state(self.linked_body_state(), evaluate_pose=evaluate_pose)
        return self._animate_head(result)

    # ------------------------------------------------------------------
    # Face v2: Semantics, 16-Patch Gizmos/PCA, Adaptive Skinning, 52-FACS + Joint/BS/PSD separation
    # ------------------------------------------------------------------
    def set_face_semantics(self, updates: Dict[str, float]) -> None:
        assert self.face_package is not None and self.face_state is not None
        self.face_semantics.update({k: float(v) for k, v in updates.items()})
        self.face_package.apply_semantics_to_state(self.face_state, self.face_semantics)
        self._cached_face_rig = None

    def set_face_patch_slider(self, patch_name: str, mode_idx: int, sigma_value: float, symmetric: bool = True) -> None:
        assert self.face_package is not None and self.face_state is not None
        pm = self.face_package.patch_model
        idx = pm.patch_names.index(patch_name)
        std = float(pm.patches[idx].pca_stds[mode_idx])
        self.face_state.pca_weights[idx][mode_idx] = float(sigma_value) * max(std, 1e-4)
        if symmetric and pm.patches[idx].symmetric_partner:
            p_name = pm.patches[idx].symmetric_partner
            if p_name in pm.patch_names and p_name != patch_name:
                p_idx = pm.patch_names.index(p_name)
                if mode_idx < len(self.face_state.pca_weights[p_idx]):
                    p_std = float(pm.patches[p_idx].pca_stds[mode_idx])
                    self.face_state.pca_weights[p_idx][mode_idx] = float(sigma_value) * max(p_std, 1e-4)
        self._cached_face_rig = None

    def translate_face_gizmo(self, patch_name: str, delta_xyz: List[float], symmetric: bool = True) -> None:
        assert self.face_package is not None and self.face_state is not None
        self.face_package.patch_model.translate_gizmo(self.face_state, patch_name, np.asarray(delta_xyz), symmetric)
        self._cached_face_rig = None

    def set_face_gizmo_translation(self, patch_name: str, xyz: List[float], symmetric: bool = True) -> None:
        assert self.face_package is not None and self.face_state is not None
        pm = self.face_package.patch_model
        idx = pm.patch_names.index(patch_name)
        t = np.asarray(xyz, dtype=np.float32)
        if symmetric and self._attachment is not None and pm.patches[idx].symmetric_partner in (None, "", patch_name):
            t = t.copy()
            t[0] = 0.
        self.face_state.translations[idx] = t
        if symmetric and pm.patches[idx].symmetric_partner:
            p_name = pm.patches[idx].symmetric_partner
            if p_name in pm.patch_names and p_name != patch_name:
                t_sym = t.copy()
                t_sym[0] = -t_sym[0]
                self.face_state.translations[pm.patch_names.index(p_name)] = t_sym
        self._cached_face_rig = None

    def set_face_gizmo_rotation(self, patch_name: str, degrees: List[float], symmetric: bool = True) -> None:
        assert self.face_package is not None and self.face_state is not None
        pm = self.face_package.patch_model
        idx = pm.patch_names.index(patch_name)
        angles = np.deg2rad(np.asarray(degrees, dtype=np.float32))
        self.face_state.rotations_xyz[idx] = angles
        partner = pm.patches[idx].symmetric_partner
        if symmetric and partner in pm.patch_names and partner != patch_name:
            # Reflect R across the YZ plane: S R S reverses Y and Z rotation.
            mirrored = angles.copy()
            mirrored[1:] *= -1
            self.face_state.rotations_xyz[pm.patch_names.index(partner)] = mirrored
        self._cached_face_rig = None

    def scale_face_gizmo(self, patch_name: str, scale: float, symmetric: bool = True) -> None:
        assert self.face_package is not None and self.face_state is not None
        self.face_package.patch_model.scale_gizmo(self.face_state, patch_name, scale, symmetric)
        self._cached_face_rig = None

    def set_face_skin_mode_deltas(self, deltas: List[float]) -> None:
        assert self.face_package is not None
        if self.face_package.face_skin_pca is None:
            return
        arr = np.zeros(self.face_package.face_skin_pca.total_modes, dtype=np.float32)
        n = min(len(deltas), len(arr))
        arr[:n] = np.asarray(deltas[:n], dtype=np.float32)
        self.face_skin_mode_deltas = arr
        self._cached_face_rig = None

    def set_face_expression_region_gains(self, gains: Dict[str, float]) -> None:
        self.face_region_expr_gains.update({k: float(v) for k, v in gains.items()})
        self._cached_face_rig = None

    def conform_face(
        self,
        target_vertices: np.ndarray,
        target_faces: Optional[np.ndarray] = None,
        target_landmarks: Optional[Dict[str, np.ndarray]] = None,
        same_topology: bool = False,
        config: Optional[FaceConformConfig] = None,
    ) -> ConformReport:
        assert self.face_package is not None
        conformer = FaceConformer(self.face_package.patch_model, config=config)
        self.face_state, report = conformer.conform(
            target_vertices, target_faces=target_faces, target_landmarks=target_landmarks, same_topology=same_topology
        )
        self._cached_face_rig = None
        return report

    def set_face_expression_curves(self, curves: Dict[str, float]) -> None:
        self.active_face_curves.update({k: float(v) for k, v in curves.items()})

    def reset_face_animation(self) -> None:
        """Strictly zero all RigLogic animation curves & diagnostic gains (pure Neutral Base for Sculpting!)."""
        self.active_face_curves = {k: 0.0 for k in self.active_face_curves}
        self.teeth_preview_jaw_open = 0.0
        self.face_joint_gain = 1.0
        self.face_bs_gain = 1.0
        self.face_psd_gain = 1.0
        for k in list(self.face_region_expr_gains.keys()):
            self.face_region_expr_gains[k] = 1.0
        self._cached_face_rig = None

    def set_face_teeth(self, props: Dict[str, float], preview_jaw_open: Optional[float] = None) -> None:
        """Update MetaHuman-aligned neutral Teeth sculpting properties (+ optional transient jaw preview)."""
        cur = self.teeth_props.to_dict()
        for k, v in props.items():
            if k in cur:
                cur[k] = float(v)
        self.teeth_props = TeethProperties.from_dict(cur)
        if preview_jaw_open is not None:
            self.teeth_preview_jaw_open = float(np.clip(preview_jaw_open, 0.0, 1.0))

    def get_face_combined_topology(self) -> Tuple[np.ndarray, int, int, int]:
        """Return combined (faces, n_head_v, n_upper_teeth_v, n_lower_teeth_v) for unified rendering."""
        assert self.face_package is not None
        arch = self.face_package.patch_model.archetype
        f_head = arch.faces.astype(np.uint32)
        n_head = arch.num_vertices
        if not self._teeth_base:
            return f_head, n_head, 0, 0
        uv, uf, _ = self._teeth_base["teeth_upper"]
        lv, lf, _ = self._teeth_base["teeth_lower"]
        f_comb = np.concatenate(
            [f_head, uf.astype(np.uint32) + n_head, lf.astype(np.uint32) + n_head + len(uv)],
            axis=0,
        )
        return f_comb, n_head, len(uv), len(lv)

    def _evaluate_teeth_world(
        self,
        neutral_joints: np.ndarray,
        world_mats: Optional[np.ndarray] = None,
        inv_bind_mats: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate sculpted upper & lower teeth meshes rigidly driven by head & jaw transforms."""
        uv_base, _, um = self._teeth_base["teeth_upper"]
        lv_base, _, lm = self._teeth_base["teeth_lower"]
        # 1) Apply neutral TeethProperties sculpting
        uv = deform_teeth_vertices(uv_base, um, self.teeth_props, is_upper=True)
        lv = deform_teeth_vertices(lv_base, lm, self.teeth_props, is_upper=False)
        # 2) Track sculpted neutral face mouth shift (keeps teeth centered behind sculpted lips!)
        cur_mouth = neutral_joints[self._lip_joint_indices].mean(axis=0)
        mouth_shift = (cur_mouth - self._base_mouth_center).astype(np.float32)
        uv = uv + mouth_shift[None, :]
        lv = lv + mouth_shift[None, :]
        # 3) Rigidly apply live RigLogic head / jaw animation matrices (M_world @ inv(M_bind))!
        if world_mats is not None and inv_bind_mats is not None:
            for pts_ref, j_idx in [(uv, self._head_joint_idx), (lv, self._jaw_joint_idx)]:
                M = (world_mats[j_idx] @ inv_bind_mats[j_idx]).astype(np.float32)
                pts_h = np.concatenate([pts_ref, np.ones((len(pts_ref), 1), dtype=np.float32)], axis=1)
                pts_ref[:] = (pts_h @ M.T)[:, :3]
        return uv, lv

    def ensure_face_rig(self) -> OpenRigLogic:
        assert self.face_package is not None and self.face_state is not None
        if self._cached_face_rig is None:
            self._cached_face_rig, self._cached_accessories = self.face_package.regenerate_face_rig(
                self.face_state,
                apply_deformation_transfer_for_deltas=False,
                skin_mode_deltas=self.face_skin_mode_deltas,
                region_expression_gains=self.face_region_expr_gains,
            )
        return self._cached_face_rig

    def evaluate_face(self, with_expressions: bool = True, include_teeth: bool = False) -> Dict[str, object]:
        assert self.face_package is not None and self.face_state is not None
        if self._attachment is not None:
            full = self.body_model.evaluate_fast_interactive(self.linked_body_state(), evaluate_pose=False,
                                                             compute_measurements=False)
            if with_expressions:
                self._animate_head(full)
            j = full["world_joints"][self._attached_joints]
            return dict(vertices=full["vertices"][self._attachment.body_vertex_indices] - j[0],
                        world_joints=j - j[0], animated_maps=np.empty(0, dtype=np.float32),
                        skin_weights=self._attachment.default_skin_weights, accessories={})
        # Merge transient teeth preview jawOpen ONLY if explicitly active during teeth sculpting
        eff_curves = dict(self.active_face_curves) if with_expressions else {}
        if self.teeth_preview_jaw_open > 1e-4:
            eff_curves["CTRL_jawOpen"] = max(float(eff_curves.get("CTRL_jawOpen", 0.0)), self.teeth_preview_jaw_open)

        has_active_curves = any(abs(v) > 1e-6 for v in eff_curves.values())
        neutral_j, neutral_v = self.face_package.patch_model.evaluate_state(self.face_state)

        if has_active_curves:
            rig = self.ensure_face_rig()
            gui_t = rig.gui_dict_to_tensor(eff_curves)
            with torch.no_grad():
                st = rig(
                    gui_controls=gui_t,
                    joint_gain=self.face_joint_gain,
                    bs_gain=self.face_bs_gain,
                    psd_gain=self.face_psd_gain,
                )
            verts = st.vertices.detach().cpu().numpy()
            w_mats = st.world_matrices.detach().cpu().numpy()
            inv_b_np = rig.inv_bind_matrices.detach().cpu().numpy()
            joints = w_mats[:, :3, 3]
            anim_maps = st.animated_maps.detach().cpu().numpy()
            if include_teeth and self._teeth_base:
                uv, lv = self._evaluate_teeth_world(neutral_j, w_mats, inv_b_np)
                verts = np.concatenate([verts, uv, lv], axis=0)
            return {
                "vertices": verts,
                "world_joints": joints,
                "animated_maps": anim_maps,
                "skin_weights": rig.skin_weights.detach().cpu().numpy(),
                "accessories": self._cached_accessories,
            }

        # Ultra-fast neutral patch evaluation (<1 ms) — pure Neutral Base Shape!
        verts = neutral_v
        if include_teeth and self._teeth_base:
            uv, lv = self._evaluate_teeth_world(neutral_j, None, None)
            verts = np.concatenate([verts, uv, lv], axis=0)
        n_maps = len(self.face_package.base_rig.schema.animated_map_names)
        return {
            "vertices": verts,
            "world_joints": neutral_j,
            "animated_maps": np.zeros(n_maps, dtype=np.float32),
            "accessories": self._cached_accessories,
        }

    # ------------------------------------------------------------------
    # Creature / Non-Humanoid Track (Asymmetric Organs, Bone Proportions, Custom RigLogic & Retargeting)
    # ------------------------------------------------------------------
    def set_creature_semantics(self, updates: Dict[str, float]) -> None:
        assert self.creature_package is not None and self.creature_state is not None
        self.creature_semantics.update({k: float(v) for k, v in updates.items()})
        self.creature_package.apply_semantics_to_state(self.creature_state, self.creature_semantics)
        self._cached_creature_rig = None

    def set_creature_bone_proportions(self, updates: Dict[str, float]) -> None:
        assert self.creature_state is not None
        for k, v in updates.items():
            self.creature_state.bone_proportion_scales[k] = float(v)
        self._cached_creature_rig = None

    def set_creature_patch(
        self,
        patch_name: str,
        scale: float = 1.0,
        translation: Optional[List[float]] = None,
        mode_sigmas: Optional[List[float]] = None,
        symmetric: bool = False,
    ) -> None:
        assert self.creature_package is not None and self.creature_state is not None
        pm = self.creature_package.patch_model
        idx = pm.patch_names.index(patch_name)
        pm.scale_gizmo(self.creature_state, patch_name, scale, symmetric=symmetric)
        if translation is not None:
            t = np.asarray(translation, dtype=np.float32)
            self.creature_state.translations[idx] = t
            if symmetric and pm.patches[idx].symmetric_partner:
                p_name = pm.patches[idx].symmetric_partner
                if p_name in pm.patch_names and p_name != patch_name:
                    t_sym = t.copy()
                    t_sym[0] = -t_sym[0]
                    self.creature_state.translations[pm.patch_names.index(p_name)] = t_sym
        if mode_sigmas is not None:
            for m_i, sig in enumerate(mode_sigmas):
                if m_i < len(pm.patches[idx].pca_stds):
                    std = float(pm.patches[idx].pca_stds[m_i])
                    self.creature_state.pca_weights[idx][m_i] = float(sig) * max(std, 1e-4)
        self._cached_creature_rig = None

    def reset_creature_animation(self) -> None:
        self.active_creature_curves = {k: 0.0 for k in self.active_creature_curves}
        self.creature_joint_gain = 1.0
        self.creature_bs_gain = 1.0
        self.creature_psd_gain = 1.0

    def reset_creature_sculpt(self) -> None:
        assert self.creature_package is not None
        self.creature_state = self.creature_package.patch_model.create_state()
        if self.creature_package.semantic_map:
            self.creature_semantics = self.creature_package.semantic_map.default_semantics()
        self.reset_creature_animation()
        self._cached_creature_rig = None

    def set_creature_curves(self, curves: Dict[str, float]) -> None:
        self.active_creature_curves.update({k: float(v) for k, v in curves.items()})

    def retarget_arkit_to_creature(self, arkit_curves: Dict[str, float]) -> Dict[str, float]:
        """Drive asymmetric creature OpenRigLogic live from Human ARKit-52 mocap curves via CurveRetargeter."""
        assert self.creature_retargeter is not None and self.creature_package is not None
        ret = self.creature_retargeter
        x = np.zeros((1, len(ret.source_curve_names)), dtype=np.float32)
        for i, name in enumerate(ret.source_curve_names):
            if name in arkit_curves:
                x[0, i] = float(arkit_curves[name])
            elif name.replace("CTRL_", "") in arkit_curves:
                x[0, i] = float(arkit_curves[name.replace("CTRL_", "")])
        dev = ret.target_min.device
        with torch.no_grad():
            y = ret(torch.tensor(x, dtype=torch.float32, device=dev))[0].cpu().numpy()
        out = {n: float(v) for n, v in zip(ret.target_curve_names, y)}
        self.active_creature_curves = dict(out)
        return out

    def conform_creature(
        self,
        target_vertices: np.ndarray,
        target_faces: Optional[np.ndarray] = None,
        target_landmarks: Optional[Dict[str, np.ndarray]] = None,
        same_topology: bool = False,
        config: Optional[FaceConformConfig] = None,
    ) -> ConformReport:
        assert self.creature_package is not None
        conformer = FaceConformer(self.creature_package.patch_model, config=config)
        self.creature_state, report = conformer.conform(
            target_vertices, target_faces=target_faces, target_landmarks=target_landmarks, same_topology=same_topology
        )
        self._cached_creature_rig = None
        return report

    def ensure_creature_rig(self) -> OpenRigLogic:
        assert self.creature_package is not None and self.creature_state is not None
        if self._cached_creature_rig is None:
            self._cached_creature_rig, self._cached_creature_accessories = self.creature_package.regenerate_face_rig(
                self.creature_state,
                apply_deformation_transfer_for_deltas=False,
            )
        return self._cached_creature_rig

    def evaluate_creature(self, with_expressions: bool = True) -> Dict[str, object]:
        assert self.creature_package is not None and self.creature_state is not None
        eff_curves = dict(self.active_creature_curves) if with_expressions else {}
        has_active = any(abs(v) > 1e-6 for v in eff_curves.values())
        neutral_j, neutral_v = self.creature_package.patch_model.evaluate_state(self.creature_state)

        if has_active:
            rig = self.ensure_creature_rig()
            gui_t = rig.gui_dict_to_tensor(eff_curves)
            with torch.no_grad():
                st = rig(
                    gui_controls=gui_t,
                    joint_gain=self.creature_joint_gain,
                    bs_gain=self.creature_bs_gain,
                    psd_gain=self.creature_psd_gain,
                )
            verts = st.vertices.detach().cpu().numpy()
            joints = st.world_matrices.detach().cpu().numpy()[:, :3, 3]
            anim_maps = st.animated_maps.detach().cpu().numpy()
            return {
                "vertices": verts,
                "world_joints": joints,
                "animated_maps": anim_maps,
                "skin_weights": rig.skin_weights.detach().cpu().numpy(),
            }

        n_maps = len(self.creature_package.base_rig.schema.animated_map_names)
        return {
            "vertices": neutral_v,
            "world_joints": neutral_j,
            "animated_maps": np.zeros(n_maps, dtype=np.float32),
        }
