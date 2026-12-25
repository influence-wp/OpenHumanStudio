"""Face PatchBlendModel (mirrors MetaHuman PatchBlendModel & PatchBlendModelDataManipulator).

Each facial region (patch r) has:
- Local similarity transform around patch center of gravity: (rotation R_r, scale s_r, translation t_r)
- Regional PCA basis B_r with weights w_r
- Joint packing of [Face Joints (0..J-1), Mesh Vertices (J..J+V-1)] so face geometry AND bind-pose
  skeleton deform seamlessly together!
- Soft per-vertex blending weights across overlapping patches (global blend matrix).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch
import torch.nn as nn

from .skinning import compute_bind_matrices, euler_xyz_to_matrix, forward_kinematics, lbs
from .specs import ArchetypeSpec


@dataclass
class PatchRegionModel:
    """Linear PCA model for a single facial patch over its packed indices (joints + vertices)."""

    name: str
    packed_indices: np.ndarray  # (K,) indices into packed [0..J+V-1]
    blend_weights: np.ndarray  # (K,) normalized soft blend weights summing to 1 per point
    center_of_gravity: np.ndarray  # (3,)
    base_points: np.ndarray  # (K, 3) centered around center_of_gravity
    pca_modes: np.ndarray  # (K * 3, M_r)
    pca_stds: np.ndarray  # (M_r,)
    symmetric_partner: Optional[str] = None
    gizmo_index: Optional[int] = None


@dataclass
class PatchBlendState:
    """Editable state for a face character in PatchBlendModel space."""

    rotations_xyz: List[np.ndarray]  # per-patch (3,) radians
    scales: List[float]  # per-patch scalar (1.0 = neutral)
    translations: List[np.ndarray]  # per-patch (3,)
    pca_weights: List[np.ndarray]  # per-patch (M_r,)
    vertex_deltas: Optional[np.ndarray] = None  # (V, 3) non-parametric sculpted residual
    vertex_delta_scale: float = 1.0
    bone_proportion_scales: Dict[str, float] = field(default_factory=dict)  # SkeletonProportionSpec name -> scale

    def clone(self) -> "PatchBlendState":
        return PatchBlendState(
            rotations_xyz=[r.copy() for r in self.rotations_xyz],
            scales=list(self.scales),
            translations=[t.copy() for t in self.translations],
            pca_weights=[w.copy() for w in self.pca_weights],
            vertex_deltas=None if self.vertex_deltas is None else self.vertex_deltas.copy(),
            vertex_delta_scale=float(self.vertex_delta_scale),
            bone_proportion_scales=dict(self.bone_proportion_scales),
        )

    def concatenate_pca_weights(self) -> np.ndarray:
        if not self.pca_weights:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate([w.astype(np.float32) for w in self.pca_weights], axis=0)


class PatchBlendModel(nn.Module):
    """Differentiable multi-patch face identity model jointly encoding joints and vertices."""

    def __init__(
        self,
        archetype: ArchetypeSpec,
        num_joints: int,
        base_packed: np.ndarray,  # (J + V, 3)
        patches: List[PatchRegionModel],
    ):
        super().__init__()
        self.archetype = archetype
        self.num_joints = int(num_joints)
        self.num_vertices = archetype.num_vertices
        self.total_packed = self.num_joints + self.num_vertices
        self.patches = patches
        self.patch_names = [p.name for p in patches]

        self.register_buffer("base_packed", torch.tensor(base_packed, dtype=torch.float32))
        for i, p in enumerate(patches):
            self.register_buffer(f"p_idx_{i}", torch.tensor(p.packed_indices, dtype=torch.long))
            self.register_buffer(f"p_w_{i}", torch.tensor(p.blend_weights, dtype=torch.float32))
            self.register_buffer(f"p_cog_{i}", torch.tensor(p.center_of_gravity, dtype=torch.float32))
            self.register_buffer(f"p_base_{i}", torch.tensor(p.base_points, dtype=torch.float32))
            self.register_buffer(f"p_modes_{i}", torch.tensor(p.pca_modes, dtype=torch.float32))

        # Precompute exact sparse surface-to-joint coupling matrix S_jv (J, V) so ALL facial bones
        # track sculpted surface edits (Gizmo / Patch PCA / non-parametric vertex_deltas) with 0mm drift!
        s_jv = self._build_surface_joint_coupling(base_packed, archetype, self.num_joints)
        self.register_buffer("surface_joint_coupling", torch.tensor(s_jv, dtype=torch.float32))

        # Precompute boundary-seam displacement smoother + rigid eyeball socket-seating data
        # (prevents patch-boundary triangle fold-over AND eyeball poke-through during aggressive sculpting!)
        b_mask, nbr_src, nbr_dst, inv_deg = self._build_boundary_smoother(base_packed, archetype, patches, self.num_joints)
        self.register_buffer("seam_smooth_mask", torch.tensor(b_mask, dtype=torch.float32))
        self.register_buffer("nbr_src", torch.tensor(nbr_src, dtype=torch.long))
        self.register_buffer("nbr_dst", torch.tensor(nbr_dst, dtype=torch.long))
        self.register_buffer("nbr_inv_deg", torch.tensor(inv_deg, dtype=torch.float32))
        # Registered heads already include the lids and their measured eye surfaces.
        self._eyeball_groups = (self._detect_eyeball_groups(base_packed, archetype, self.num_joints)
                                if archetype.body_vertex_indices is None else [])

    @staticmethod
    def _build_boundary_smoother(
        base_packed: np.ndarray,
        archetype: ArchetypeSpec,
        patches: List[PatchRegionModel],
        num_joints: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build 1-ring neighbor scatter buffers & patch-transition mask (0 inside neutral, smooth at seams)."""
        V = archetype.num_vertices
        R = len(patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(patches):
            vm = p.packed_indices >= num_joints
            vi = p.packed_indices[vm] - num_joints
            W[i, vi] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0)
        w_max = W_norm.max(axis=0)  # 1.0 deep inside single patch, ~0.5 on seams!
        # Smooth bell peaking at patch overlap seams + mild global floor (0.18) to prevent fold-over
        b_mask = np.clip(4.0 * w_max * (1.0 - w_max) + 0.18, 0.0, 1.0).astype(np.float32)

        # Build undirected mesh adjacency edges
        faces = archetype.faces.astype(np.int64)
        e0 = np.stack([faces[:, 0], faces[:, 1]], axis=1)
        e1 = np.stack([faces[:, 1], faces[:, 2]], axis=1)
        e2 = np.stack([faces[:, 2], faces[:, 0]], axis=1)
        edges = np.concatenate([e0, e1, e2, e0[:, ::-1], e1[:, ::-1], e2[:, ::-1]], axis=0)
        # Deduplicate edges
        keys = edges[:, 0] * V + edges[:, 1]
        _, uniq = np.unique(keys, return_index=True)
        edges = edges[uniq]
        deg = np.bincount(edges[:, 0], minlength=V).astype(np.float32)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
        return b_mask, edges[:, 1].astype(np.int64), edges[:, 0].astype(np.int64), inv_deg

    @staticmethod
    def _detect_eyeball_groups(
        base_packed: np.ndarray,
        archetype: ArchetypeSpec,
        num_joints: int,
    ) -> List[Dict[str, object]]:
        """Detect rigid eyeball vertex sets and surrounding socket/lid anchors from OrganSpec (or legacy L/R fallback).

        Supports arbitrary eyeball counts: 0, 1 (cyclops), 2 (humanoid), 3+ (alien/monster).
        """
        groups: List[Dict[str, object]] = []
        sw = archetype.default_skin_weights
        if sw is None or archetype.skeleton is None:
            return groups
        v0 = base_packed[num_joints:].astype(np.float32)
        jnames = archetype.skeleton.joint_names

        # Build candidate specs from OrganSpec first; fall back to legacy eye.L / eye.R if organs is empty
        eye_specs: List[Tuple[str, List[str], np.ndarray]] = []
        if archetype.organs:
            for org in archetype.organs:
                if org.kind == "eyeball":
                    f_ax = np.asarray(org.front_axis, dtype=np.float32)
                    f_ax = f_ax / (float(np.linalg.norm(f_ax)) + 1e-8)
                    for jn in org.joint_names:
                        eye_specs.append((jn, list(org.surrounding_joint_names), f_ax))
        else:
            for side in ("L", "R"):
                eye_specs.append(
                    (f"eye.{side}", [f"orbicularis03.{side}", f"orbicularis04.{side}"], np.array([0.0, 0.0, 1.0], dtype=np.float32))
                )

        for eye_name, surr_names, front_axis in eye_specs:
            if eye_name not in jnames:
                continue
            ei = jnames.index(eye_name)
            eb_idx = np.where(sw[:, ei] > 0.5)[0].astype(np.int64)
            if len(eb_idx) < 8:
                continue
            eb_pts = v0[eb_idx]
            # Estimate true sphere center & radius along front_axis so ANY eyeball size works (human ~12mm, cyclops ~32mm!)
            bbox_min = eb_pts.min(axis=0)
            bbox_max = eb_pts.max(axis=0)
            extents = bbox_max - bbox_min
            # Median axis half-extent is robust for both full spheres and front-hemisphere eyes
            r_eye = float(np.clip(0.5 * np.median(extents), 0.008, 0.080))
            proj_front = eb_pts @ front_axis
            c_eye = 0.5 * (bbox_min + bbox_max)
            # Align center along front_axis from anterior pole so hemisphere eyeballs also get true sphere center
            c_along = float(proj_front.max()) - r_eye
            c_eye = c_eye + (c_along - float(c_eye @ front_axis)) * front_axis
            c_eye = c_eye.astype(np.float32)

            lid_bones = [jnames.index(n) for n in surr_names if n in jnames]
            eb_mask = sw[:, ei] > 0.5
            if lid_bones:
                lid_idx = np.where((sw[:, lid_bones].sum(axis=1) > 0.20) & (~eb_mask))[0].astype(np.int64)
            else:
                d_c = np.linalg.norm(v0 - c_eye[None, :], axis=1)
                lid_idx = np.where((d_c < r_eye * 1.45) & (~eb_mask))[0].astype(np.int64)
            if len(lid_idx) < 4:
                continue
            groups.append({
                "eb_idx": eb_idx,
                "lid_idx": lid_idx,
                "center0": c_eye,
                "radius": r_eye,
                "front_axis": front_axis,
            })
        return groups

    @staticmethod
    def _build_surface_joint_coupling(
        base_packed: np.ndarray,
        archetype: ArchetypeSpec,
        num_joints: int,
    ) -> np.ndarray:
        """Build convex vertex-to-joint displacement weights S_jv (J, V) so joints stay locked to mesh."""
        J = num_joints
        v0 = base_packed[J:].astype(np.float32)  # (V, 3)
        j0 = base_packed[:J].astype(np.float32)  # (J, 3)
        V = v0.shape[0]
        S = np.zeros((J, V), dtype=np.float32)
        sw = archetype.identity_weights if archetype.identity_weights is not None else archetype.default_skin_weights
        jnames = archetype.skeleton.joint_names if archetype.skeleton is not None else [f"j_{i}" for i in range(J)]

        # Build organ-driven eyeball/socket joint -> eyeball joint mapping (supports 1 cyclops eye, 3 eyes, or 2 human eyes)
        eyeball_pivot_ref: Dict[int, int] = {}
        if archetype.organs:
            for org in archetype.organs:
                if org.kind == "eyeball" and org.joint_names:
                    ref_jn = org.joint_names[0]
                    if ref_jn in jnames:
                        ref_idx = jnames.index(ref_jn)
                        for jn in list(org.joint_names) + list(org.surrounding_joint_names):
                            if jn in jnames:
                                eyeball_pivot_ref[jnames.index(jn)] = ref_idx

        anchors = archetype.skeleton.surface_joint_vertex_map if archetype.skeleton is not None else {}
        for j in range(J):
            if j in anchors:
                S[j, anchors[j]] = 1.0
                continue
            jname = jnames[j].lower()
            dists = np.linalg.norm(v0 - j0[j][None, :], axis=1)
            min_d = float(dists.min())

            # 1) Eyeball & eyelid pivot bones stay dead-center inside their eyeball sphere!
            if sw is not None and j in eyeball_pivot_ref:
                eb_v = np.where(sw[:, eyeball_pivot_ref[j]] > 0.5)[0]
                if len(eb_v) > 0:
                    S[j, eb_v] = 1.0 / len(eb_v)
                    continue
            elif sw is not None and not archetype.organs and any(tok in jname for tok in ("eye.l", "eye.r", "orbicularis03", "orbicularis04")):
                side = ".l" if jname.endswith(".l") else (".r" if jname.endswith(".r") else "")
                eye_ref = f"eye{side}"
                ref_idx = next((idx for idx, n in enumerate(jnames) if n.lower() == eye_ref), j)
                eb_v = np.where(sw[:, ref_idx] > 0.5)[0]
                if len(eb_v) > 0:
                    S[j, eb_v] = 1.0 / len(eb_v)
                    continue

            # 2) Surface facial muscle bones (within 10mm of mesh surface): bind tightly to nearest surface verts
            if min_d < 0.010:
                # Prefer vertices skinned to this bone when available, else nearest 6 surface vertices
                cand = np.where(sw[:, j] > 0.05)[0] if (sw is not None and np.any(sw[:, j] > 0.05)) else np.arange(V)
                c_dists = dists[cand]
                k = min(6, len(cand))
                top_local = np.argpartition(c_dists, k - 1)[:k]
                top_v = cand[top_local]
                td = c_dists[top_local]
                sigma = max(float(td.min()) + 0.004, 0.004)
                w = np.exp(-((td / sigma) ** 2))
                w /= w.sum() + 1e-8
                S[j, top_v] = w.astype(np.float32)
                continue

            # 3) Deep structural/pivot bones (jaw, head, neck): bind to weighted skinned vertices or nearest ring
            if sw is not None and float(sw[:, j].sum()) > 1e-4:
                w = sw[:, j].astype(np.float32)
                # Keep top-64 skinned vertices for sparsity and crispness
                if len(w) > 64:
                    top_v = np.argpartition(w, -64)[-64:]
                    w_sub = w[top_v]
                    S[j, top_v] = w_sub / (float(w_sub.sum()) + 1e-8)
                else:
                    S[j] = w / (float(w.sum()) + 1e-8)
            else:
                k = min(12, V)
                top_v = np.argpartition(dists, k - 1)[:k]
                td = dists[top_v]
                w = np.exp(-((td / (float(td.mean()) + 1e-5)) ** 2))
                S[j, top_v] = (w / (float(w.sum()) + 1e-8)).astype(np.float32)
        return S

    @property
    def num_patches(self) -> int:
        return len(self.patches)

    def create_state(self) -> PatchBlendState:
        return PatchBlendState(
            rotations_xyz=[np.zeros(3, dtype=np.float32) for _ in self.patches],
            scales=[1.0 for _ in self.patches],
            translations=[np.zeros(3, dtype=np.float32) for _ in self.patches],
            pca_weights=[np.zeros(p.pca_modes.shape[1], dtype=np.float32) for p in self.patches],
            bone_proportion_scales={sp.name: 1.0 for sp in self.archetype.skeleton_proportions},
        )

    def evaluate_packed_torch(
        self,
        rotations_xyz: List[torch.Tensor],
        scales: List[torch.Tensor],
        translations: List[torch.Tensor],
        pca_weights: List[torch.Tensor],
        vertex_deltas: Optional[torch.Tensor] = None,
        vertex_delta_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate (joint_world_positions (J, 3), mesh_vertices (V, 3)) differentiably."""
        dev = self.base_packed.device
        dtype = self.base_packed.dtype

        accum = torch.zeros((self.total_packed, 3), dtype=dtype, device=dev)
        weight_sum = torch.zeros((self.total_packed, 1), dtype=dtype, device=dev)

        for i, p in enumerate(self.patches):
            idx = getattr(self, f"p_idx_{i}")
            w = getattr(self, f"p_w_{i}").unsqueeze(-1)  # (K, 1)
            cog = getattr(self, f"p_cog_{i}")  # (3,)
            base = getattr(self, f"p_base_{i}")  # (K, 3)
            modes = getattr(self, f"p_modes_{i}")  # (K*3, M_r)

            local_pts = base
            if modes.shape[1] > 0 and pca_weights[i].numel() > 0:
                local_pts = local_pts + (modes @ pca_weights[i]).reshape(-1, 3)

            R = euler_xyz_to_matrix(rotations_xyz[i])  # (3, 3)
            # p_deformed = R * scale * local_pts + cog + translation
            transformed = torch.matmul(local_pts * scales[i], R.T) + cog + translations[i]
            accum = accum.index_add(0, idx, transformed * w)
            weight_sum = weight_sum.index_add(0, idx, w)

        # Fallback to base_packed for any uncovered index
        covered = weight_sum > 1e-6
        packed = torch.where(covered, accum / torch.clamp(weight_sum, min=1e-6), self.base_packed)

        verts = packed[self.num_joints :]
        if vertex_deltas is not None and vertex_delta_scale != 0.0:
            verts = verts + vertex_deltas * vertex_delta_scale

        base_j = self.base_packed[: self.num_joints]
        base_v = self.base_packed[self.num_joints :]

        # 1) Displacement-field seam smoothing (zero-cost at neutral, prevents patch-boundary folding!)
        dv = verts - base_v
        # Registered partitions are already blended in displacement space. Diffusing the
        # result again across thin cavities moves their two walls by different amounts.
        if (self.archetype.body_vertex_indices is None and self.nbr_src.numel() > 0
                and float(torch.max(torch.abs(dv)).item()) > 1e-6):
            bm = self.seam_smooth_mask.unsqueeze(-1)  # (V, 1)
            inv_d = self.nbr_inv_deg.unsqueeze(-1)
            for _ in range(3):
                nbr_sum = torch.zeros_like(dv)
                nbr_sum.index_add_(0, self.nbr_dst, dv[self.nbr_src])
                nbr_avg = nbr_sum * inv_d
                dv = dv + 0.45 * bm * (nbr_avg - dv)
            verts = base_v + dv

        # 2) Rigid Eyeball Socket Seating + Spherical Eyelid Clearance Guard
        #    Ensures eyeballs stay rigidly centered inside sculpted eye sockets and NEVER pop through eyelids!
        if self._eyeball_groups and float(torch.max(torch.abs(verts - base_v)).item()) > 1e-6:
            verts = verts.clone()
            for grp in self._eyeball_groups:
                eb_idx = torch.tensor(grp["eb_idx"], dtype=torch.long, device=dev)
                lid_idx = torch.tensor(grp["lid_idx"], dtype=torch.long, device=dev)
                c0 = torch.tensor(grp["center0"], dtype=dtype, device=dev)
                r_eye = float(grp["radius"])
                # Track orbital eyelid rim centroid rigidly (no eyeball shear/pop-out!)
                rim_shift = torch.mean(verts[lid_idx] - base_v[lid_idx], dim=0)
                verts[eb_idx] = base_v[eb_idx] + rim_shift
                # Push any encroaching anterior eyelid skin safely outside eyeball sphere (r >= r_eye + 1.4mm)
                c_new = c0 + rim_shift
                f_ax = torch.tensor(grp.get("front_axis", [0.0, 0.0, 1.0]), dtype=dtype, device=dev).unsqueeze(0)
                lid_vecs = verts[lid_idx] - c_new.unsqueeze(0)
                lid_d = torch.linalg.norm(lid_vecs, dim=1, keepdim=True)
                min_r = r_eye + 0.0014
                front_proj = torch.sum(lid_vecs * f_ax, dim=1, keepdim=True)
                need_push = (lid_d < min_r) & (front_proj > 0.0)
                pushed = c_new.unsqueeze(0) + (lid_vecs / torch.clamp(lid_d, min=1e-6)) * min_r
                verts[lid_idx] = torch.where(need_push, pushed, verts[lid_idx])

        # 3) Couple facial/creature bones directly to the evaluated sculpted surface so joints NEVER lag or float!
        joints = base_j + torch.matmul(self.surface_joint_coupling, verts - base_v)
        return joints, verts

    def _apply_bone_proportions(
        self,
        joints: torch.Tensor,
        verts: torch.Tensor,
        bone_proportion_scales: Optional[Dict[str, float]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scale declared bone chains (SkeletonProportionSpec) and propagate cleanly via LBS.

        Crucial for non-humanoid single-archetype rigs (N=1) and asymmetric appendages (ears, horns, tails, jaws).
        """
        if (
            not bone_proportion_scales
            or not self.archetype.skeleton_proportions
            or self.archetype.skeleton is None
            or self.archetype.default_skin_weights is None
        ):
            return joints, verts

        active_props = [
            (sp, float(bone_proportion_scales[sp.name]))
            for sp in self.archetype.skeleton_proportions
            if sp.name in bone_proportion_scales and abs(float(bone_proportion_scales[sp.name]) - 1.0) > 1e-4
        ]
        if not active_props:
            return joints, verts

        dev = joints.device
        dtype = joints.dtype
        skel = self.archetype.skeleton
        parents = skel.parent_indices
        J = self.num_joints

        # Build local rest offsets from current sculpted world joints
        local_t_base = torch.stack(
            [joints[j] if parents[j] < 0 else (joints[j] - joints[parents[j]]) for j in range(J)],
            dim=0,
        )
        rest_r = torch.zeros((J, 3), dtype=dtype, device=dev)
        _, inv_bind = compute_bind_matrices(local_t_base, rest_r, parents)

        local_t_scaled = local_t_base.clone()
        for sp, sc in active_props:
            sc_clamped = float(np.clip(sc, sp.min_scale, sp.max_scale))
            for j_idx in sp.joint_indices:
                if 0 <= j_idx < J:
                    for ax in sp.scale_axes:
                        local_t_scaled[j_idx, ax] = local_t_scaled[j_idx, ax] * sc_clamped

        wm_prop = forward_kinematics(local_t_scaled, rest_r, parents)
        sw_t = torch.tensor(self.archetype.default_skin_weights, dtype=dtype, device=dev)
        v_prop = lbs(verts, sw_t, wm_prop, inv_bind)
        j_prop = wm_prop[:, :3, 3]
        return j_prop, v_prop

    def evaluate_state(self, state: PatchBlendState) -> Tuple[np.ndarray, np.ndarray]:
        """Return (joint_world_positions (J, 3), mesh_vertices (V, 3))."""
        dev = self.base_packed.device
        with torch.no_grad():
            rots = [torch.tensor(r, dtype=torch.float32, device=dev) for r in state.rotations_xyz]
            sc = [torch.tensor(s, dtype=torch.float32, device=dev) for s in state.scales]
            tr = [torch.tensor(t, dtype=torch.float32, device=dev) for t in state.translations]
            pw = [torch.tensor(w, dtype=torch.float32, device=dev) for w in state.pca_weights]
            vd = (
                None
                if state.vertex_deltas is None
                else torch.tensor(state.vertex_deltas, dtype=torch.float32, device=dev)
            )
            j, v = self.evaluate_packed_torch(rots, sc, tr, pw, vd, state.vertex_delta_scale)
            j, v = self._apply_bone_proportions(j, v, state.bone_proportion_scales)
            return j.cpu().numpy(), v.cpu().numpy()

    def patch_smoothness_loss(
        self,
        rotations_xyz: List[torch.Tensor],
        scales: List[torch.Tensor],
        translations: List[torch.Tensor],
        pca_weights: List[torch.Tensor],
    ) -> torch.Tensor:
        """Penalize disagreement between overlapping patches on shared vertices (mirrors EvaluatePatchSmoothness)."""
        dev = self.base_packed.device
        _, verts = self.evaluate_packed_torch(rotations_xyz, scales, translations, pca_weights)
        # Re-evaluate each patch and compare to blended consensus on overlap
        joints, _ = self.evaluate_packed_torch(rotations_xyz, scales, translations, pca_weights)
        consensus = torch.cat([joints, verts], dim=0)

        loss = torch.tensor(0.0, device=dev)
        for i in range(self.num_patches):
            idx = getattr(self, f"p_idx_{i}")
            w = getattr(self, f"p_w_{i}").unsqueeze(-1)
            cog = getattr(self, f"p_cog_{i}")
            base = getattr(self, f"p_base_{i}")
            modes = getattr(self, f"p_modes_{i}")
            local_pts = base + (modes @ pca_weights[i]).reshape(-1, 3) if modes.shape[1] > 0 else base
            R = euler_xyz_to_matrix(rotations_xyz[i])
            transformed = torch.matmul(local_pts * scales[i], R.T) + cog + translations[i]
            diff = (transformed - consensus[idx]) * w
            loss = loss + torch.mean(diff * diff)
        return loss / max(self.num_patches, 1)

    def translate_gizmo(
        self,
        state: PatchBlendState,
        patch_name: str,
        delta_xyz: np.ndarray,
        symmetric: bool = True,
    ) -> None:
        """Interactive patch gizmo translation with optional L/R symmetry."""
        idx = self.patch_names.index(patch_name)
        d = np.asarray(delta_xyz, dtype=np.float32)
        if (symmetric and self.archetype.body_vertex_indices is not None
                and self.patches[idx].symmetric_partner in (None, "", patch_name)):
            d = d.copy()
            d[0] = 0.
        state.translations[idx] = state.translations[idx] + d
        if symmetric and self.patches[idx].symmetric_partner:
            p_name = self.patches[idx].symmetric_partner
            if p_name in self.patch_names and p_name != patch_name:
                p_idx = self.patch_names.index(p_name)
                d_sym = d.copy()
                d_sym[0] = -d_sym[0]
                state.translations[p_idx] = state.translations[p_idx] + d_sym

    def scale_gizmo(
        self,
        state: PatchBlendState,
        patch_name: str,
        scale_factor: float,
        symmetric: bool = True,
    ) -> None:
        idx = self.patch_names.index(patch_name)
        state.scales[idx] = float(np.clip(scale_factor, 0.5, 1.8))
        if symmetric and self.patches[idx].symmetric_partner:
            p_name = self.patches[idx].symmetric_partner
            if p_name in self.patch_names and p_name != patch_name:
                state.scales[self.patch_names.index(p_name)] = state.scales[idx]

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.archetype.save(out / "archetype")
        meta = {
            "num_joints": self.num_joints,
            "patches": [
                {
                    "name": p.name,
                    "symmetric_partner": p.symmetric_partner,
                    "gizmo_index": p.gizmo_index,
                }
                for p in self.patches
            ],
        }
        (out / "patch_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arrays = {"base_packed": self.base_packed.detach().cpu().numpy()}
        for i, p in enumerate(self.patches):
            arrays[f"p_idx_{i}"] = p.packed_indices.astype(np.int32)
            arrays[f"p_w_{i}"] = p.blend_weights.astype(np.float32)
            arrays[f"p_cog_{i}"] = p.center_of_gravity.astype(np.float32)
            arrays[f"p_base_{i}"] = p.base_points.astype(np.float32)
            arrays[f"p_modes_{i}"] = p.pca_modes.astype(np.float32)
            arrays[f"p_stds_{i}"] = p.pca_stds.astype(np.float32)
        np.savez_compressed(out / "patch_model_data.npz", **arrays)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> "PatchBlendModel":
        in_dir = Path(directory)
        archetype = ArchetypeSpec.load(in_dir / "archetype")
        meta = json.loads((in_dir / "patch_model_meta.json").read_text(encoding="utf-8"))
        arr = np.load(in_dir / "patch_model_data.npz")
        patches: List[PatchRegionModel] = []
        for i, pm in enumerate(meta["patches"]):
            patches.append(
                PatchRegionModel(
                    name=pm["name"],
                    packed_indices=arr[f"p_idx_{i}"].astype(np.int32),
                    blend_weights=arr[f"p_w_{i}"].astype(np.float32),
                    center_of_gravity=arr[f"p_cog_{i}"].astype(np.float32),
                    base_points=arr[f"p_base_{i}"].astype(np.float32),
                    pca_modes=arr[f"p_modes_{i}"].astype(np.float32),
                    pca_stds=arr[f"p_stds_{i}"].astype(np.float32),
                    symmetric_partner=pm.get("symmetric_partner"),
                    gizmo_index=pm.get("gizmo_index"),
                )
            )
        return cls(
            archetype=archetype,
            num_joints=int(meta["num_joints"]),
            base_packed=arr["base_packed"].astype(np.float32),
            patches=patches,
        )
