"""Reverse RigLogic Compiler (Inverse Rigging for Custom Faces — Physically Bounded & Locality-Masked).

Given ANY custom face topology, custom facial skeleton, skinning weights, RigSchema,
and a dictionary of expression target meshes (1-way base expressions + 2-way/3-way
combo expressions):
1. Pass 1 (1-way Raw Expressions, GPU-batched):
   - Computes per-expression spatial locality masks so ONLY bones whose skinned vertices
     actually move in expression `e` are unlocked (prevents unrelated bones from drifting!).
   - Uses physically calibrated separate learning rates for translation (meters, ~0.5 mm/step)
     vs rotation (radians, ~0.005 rad/step) with strict anatomical bounds & L2/L1 regularization.
   - Extracts pre-skinning residual Blendshapes via Inverse-LBS, with a monotonic guard
     guaranteeing that bone deltas never fight blendshapes or explode under multi-expression
     superposition!
2. Pass 2 (2-way / 3-way PSD Combos):
   - Topologically sorted by combo arity. Evaluates lower-order superposition and decomposes
     ONLY the nonlinear residual into bounded PSD joint + residual blendshape columns.
3. Pass 3 (Optional ML Corrective Layer):
   - Trains lightweight ReLU MLP (`RigLogicMLBlock`) on arbitrary 4D performance frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ..core.rig_logic import OpenRigLogic, RigLogicMLBlock
from ..core.skinning import compute_bind_matrices, forward_kinematics, inverse_lbs, lbs
from ..core.specs import ArchetypeSpec, RigSchema, SkeletonSpec


@dataclass
class CompileRigConfig:
    joint_opt_steps: int = 60
    joint_trans_lr: float = 0.0005  # 0.5 mm/step in meter space!
    joint_rot_lr: float = 0.01      # ~0.6 deg/step in radians (enables true eyeball & jaw rotation)
    joint_trans_l2: float = 0.05
    joint_rot_l2: float = 0.0005    # light rot reg so hinge/ball joints (jaw, eyes) prefer pure rotation over shear
    joint_l1_reg: float = 1e-4
    locality_skin_thresh: float = 0.08
    locality_motion_thresh_m: float = 0.0008  # 0.8 mm minimum skinned motion to unlock a facial bone
    max_rot_rad: float = 0.45       # ~26 deg safety cap (jaw allows 0.65 rad)
    extract_residual_blendshapes: bool = True
    residual_bs_threshold: float = 1e-5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ReverseRigCompiler:
    """Compiles a custom face mesh + skeleton + expression library into a physically clean OpenRigLogic."""

    def __init__(self, config: Optional[CompileRigConfig] = None):
        self.cfg = config or CompileRigConfig()
        self.device = torch.device(self.cfg.device)

    def _compute_expression_joint_bounds(
        self,
        v0_np: np.ndarray,
        target_np: np.ndarray,
        sw_np: np.ndarray,
        skeleton: SkeletonSpec,
        archetype: Optional[ArchetypeSpec] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Determine per-joint (active_mask (J,), max_trans_m (J,), max_rot_rad (J,)) from expression locality & OrganSpec."""
        J = skeleton.num_joints
        v_delta_norm = np.linalg.norm(target_np - v0_np, axis=1)  # (V,)
        active = np.zeros(J, dtype=np.float32)
        max_trans = np.zeros(J, dtype=np.float32)
        max_rot = np.zeros(J, dtype=np.float32)

        # Structural root bones locked during facial/creature expressions (data-driven via ArchetypeSpec!)
        if archetype is not None and archetype.locked_expression_joints:
            locked_names = {n.lower() for n in archetype.locked_expression_joints}
        else:
            locked_names = {"root", "head_root", "head", "neck", "neck01", "neck02", "neck03"}

        # Organ-driven kinematics overrides (supports cyclops eyeball, asymmetric ears, horns, tentacles, jaws)
        organ_by_joint: Dict[str, object] = {}
        if archetype is not None and archetype.organs:
            for org in archetype.organs:
                for jn in org.joint_names:
                    organ_by_joint[jn.lower()] = org

        for j in range(1, J):
            jname = skeleton.joint_names[j].lower()
            if jname in locked_names:
                continue
            w_j = sw_np[:, j]
            infl = w_j > self.cfg.locality_skin_thresh
            if not np.any(infl):
                continue
            # Effective motion of vertices driven by bone j
            weighted_motion = float(np.max(w_j[infl] * v_delta_norm[infl]))
            local_peak = float(np.percentile(v_delta_norm[infl], 95))
            if weighted_motion >= self.cfg.locality_motion_thresh_m:
                active[j] = 1.0
                org = organ_by_joint.get(jname)
                if org is not None:
                    if getattr(org, "pure_rotation", False):
                        max_trans[j] = 0.0
                        max_rot[j] = float(getattr(org, "max_rot_rad", 0.55))
                    else:
                        max_trans[j] = min(local_peak * 0.90, 0.035)
                        max_rot[j] = float(getattr(org, "max_rot_rad", self.cfg.max_rot_rad))
                elif jname in {"eye.l", "eye.r", "eye_l", "eye_r", "left_eye", "right_eye"} or "eyeball" in jname:
                    max_trans[j] = 0.0
                    max_rot[j] = 0.55
                else:
                    # Physical cap: bone translation cannot exceed 90% of local surface motion!
                    max_trans[j] = min(local_peak * 0.90, 0.025)
                    max_rot[j] = 0.65 if "jaw" in jname else self.cfg.max_rot_rad

        return active, max_trans, max_rot

    def compile(
        self,
        neutral_vertices: np.ndarray,  # (V, 3)
        faces: np.ndarray,  # (F, 3)
        skeleton: SkeletonSpec,
        skin_weights: np.ndarray,  # (V, J)
        schema: RigSchema,
        expressions: Dict[str, np.ndarray],  # expr_name -> (V, 3)
        warm_start_joint_matrix: Optional[np.ndarray] = None,
        override_steps: Optional[int] = None,
        archetype: Optional[ArchetypeSpec] = None,
    ) -> Tuple[OpenRigLogic, Dict[str, float]]:
        """Compile expression meshes into OpenRigLogic with strict physical locality & stability guarantees."""
        V = neutral_vertices.shape[0]
        J = skeleton.num_joints
        dof = schema.dof_per_joint
        C = schema.num_total_controls

        v0_t = torch.tensor(neutral_vertices, dtype=torch.float32, device=self.device)
        sw_t = torch.tensor(skin_weights, dtype=torch.float32, device=self.device)
        rest_t = torch.tensor(skeleton.rest_local_translations, dtype=torch.float32, device=self.device)
        rest_r = torch.tensor(skeleton.rest_local_rotations_xyz, dtype=torch.float32, device=self.device)
        _, inv_bind = compute_bind_matrices(rest_t, rest_r, skeleton.parent_indices)

        joint_matrix = np.zeros((J * dof, C), dtype=np.float32)
        bs_matrix = np.zeros((V * 3, C), dtype=np.float32)
        errors_mm: Dict[str, float] = {}

        # ------------------------------------------------------------------
        # Pass 1: 1-way Raw Expressions (batched, locality-masked, bounded)
        # ------------------------------------------------------------------
        raw_name_to_idx = {name: i for i, name in enumerate(schema.raw_control_names)}
        raw_items = [(ename, raw_name_to_idx[ename], expressions[ename]) for ename in expressions if ename in raw_name_to_idx]

        if raw_items:
            E = len(raw_items)
            targets_np = np.stack([it[2] for it in raw_items], axis=0).astype(np.float32)  # (E, V, 3)
            targets_b = torch.tensor(targets_np, dtype=torch.float32, device=self.device)

            # Build per-expression locality masks & physical caps
            active_np = np.zeros((E, J), dtype=np.float32)
            max_t_np = np.zeros((E, J), dtype=np.float32)
            max_r_np = np.zeros((E, J), dtype=np.float32)
            for idx_e in range(E):
                a, mt, mr = self._compute_expression_joint_bounds(
                    neutral_vertices, targets_np[idx_e], skin_weights, skeleton, archetype=archetype
                )
                active_np[idx_e] = a
                max_t_np[idx_e] = mt
                max_r_np[idx_e] = mr

            active_b = torch.tensor(active_np, dtype=torch.float32, device=self.device).unsqueeze(-1)  # (E, J, 1)
            max_t_b = torch.tensor(max_t_np, dtype=torch.float32, device=self.device).unsqueeze(-1)    # (E, J, 1)
            max_r_b = torch.tensor(max_r_np, dtype=torch.float32, device=self.device).unsqueeze(-1)    # (E, J, 1)

            dt_b = torch.zeros((E, J, 3), dtype=torch.float32, device=self.device)
            dr_b = torch.zeros((E, J, 3), dtype=torch.float32, device=self.device)
            if warm_start_joint_matrix is not None:
                for idx_e, (_, col, _) in enumerate(raw_items):
                    ws = warm_start_joint_matrix[:, col].reshape(J, dof)
                    dt_b[idx_e] = torch.tensor(ws[:, :3], dtype=torch.float32, device=self.device)
                    dr_b[idx_e] = torch.tensor(ws[:, 3:6], dtype=torch.float32, device=self.device)
                dt_b = torch.clamp(dt_b * active_b, -max_t_b, max_t_b)
                dr_b = torch.clamp(dr_b * active_b, -max_r_b, max_r_b)
            dt_b.requires_grad_(True)
            dr_b.requires_grad_(True)

            v0_b = v0_t.unsqueeze(0).expand(E, -1, -1)
            rest_t_b = rest_t.unsqueeze(0).expand(E, -1, -1)
            rest_r_b = rest_r.unsqueeze(0).expand(E, -1, -1)
            inv_bind_b = inv_bind.unsqueeze(0).expand(E, -1, -1, -1)

            steps_use = override_steps if override_steps is not None else self.cfg.joint_opt_steps
            if J > 1 and steps_use > 0:
                opt = torch.optim.Adam(
                    [
                        {"params": [dt_b], "lr": self.cfg.joint_trans_lr},
                        {"params": [dr_b], "lr": self.cfg.joint_rot_lr},
                    ]
                )
                for _ in range(steps_use):
                    opt.zero_grad()
                    dt_eff = torch.clamp(dt_b, -max_t_b, max_t_b) * active_b
                    dr_eff = torch.clamp(dr_b, -max_r_b, max_r_b) * active_b
                    wm = forward_kinematics(rest_t_b + dt_eff, rest_r_b + dr_eff, skeleton.parent_indices)
                    pred = lbs(v0_b, sw_t, wm, inv_bind_b)
                    loss_geo = torch.mean((pred - targets_b) ** 2)
                    loss_reg = (
                        self.cfg.joint_trans_l2 * torch.mean(dt_eff ** 2)
                        + self.cfg.joint_rot_l2 * torch.mean(dr_eff ** 2)
                        + self.cfg.joint_l1_reg * (torch.mean(torch.abs(dt_eff)) + torch.mean(torch.abs(dr_eff)))
                    )
                    (loss_geo + loss_reg).backward()
                    opt.step()
                    with torch.no_grad():
                        dt_b.clamp_(-max_t_b, max_t_b).mul_(active_b)
                        dr_b.clamp_(-max_r_b, max_r_b).mul_(active_b)

            with torch.no_grad():
                dt_eff = torch.clamp(dt_b, -max_t_b, max_t_b) * active_b
                dr_eff = torch.clamp(dr_b, -max_r_b, max_r_b) * active_b
                wm = forward_kinematics(rest_t_b + dt_eff, rest_r_b + dr_eff, skeleton.parent_indices)
                pred_bones = lbs(v0_b, sw_t, wm, inv_bind_b)

                # Monotonic guard: if bone-only MSE didn't beat neutral MSE on any expression, zero those bones!
                mse_neutral = torch.mean((v0_b - targets_b) ** 2, dim=(1, 2))
                mse_bones = torch.mean((pred_bones - targets_b) ** 2, dim=(1, 2))
                keep = (mse_bones < mse_neutral * 0.98).float().view(E, 1, 1)
                dt_eff = dt_eff * keep
                dr_eff = dr_eff * keep

                wm = forward_kinematics(rest_t_b + dt_eff, rest_r_b + dr_eff, skeleton.parent_indices)
                if self.cfg.extract_residual_blendshapes:
                    unskinned = inverse_lbs(targets_b, sw_t, wm, inv_bind_b)
                    bs_b = unskinned - v0_b
                    # Safety guard: residual BS max norm must not exceed 1.15x original target delta!
                    orig_max = torch.max(torch.abs(targets_b - v0_b).reshape(E, -1), dim=1).values
                    bs_max = torch.max(torch.abs(bs_b).reshape(E, -1), dim=1).values
                    bad = bs_max > (orig_max * 1.15 + 1e-4)
                    if torch.any(bad):
                        dt_eff[bad] = 0.0
                        dr_eff[bad] = 0.0
                        wm = forward_kinematics(rest_t_b + dt_eff, rest_r_b + dr_eff, skeleton.parent_indices)
                        bs_b[bad] = targets_b[bad] - v0_b[bad]
                    bs_b = torch.where(torch.abs(bs_b) < self.cfg.residual_bs_threshold, torch.zeros_like(bs_b), bs_b)
                else:
                    bs_b = torch.zeros((E, V, 3), dtype=torch.float32, device=self.device)

                pred_final = lbs(v0_b + bs_b, sw_t, wm, inv_bind_b)
                jd_full = torch.zeros((E, J, dof), dtype=torch.float32, device=self.device)
                jd_full[..., :3] = dt_eff
                jd_full[..., 3:6] = dr_eff

                jd_np = jd_full.reshape(E, -1).cpu().numpy()
                bs_np = bs_b.reshape(E, -1).cpu().numpy()
                errs_b = torch.sqrt(torch.mean((pred_final - targets_b) ** 2, dim=(1, 2))).cpu().numpy() * 1000.0
                for idx_e, (ename, col, _) in enumerate(raw_items):
                    joint_matrix[:, col] = jd_np[idx_e]
                    bs_matrix[:, col] = bs_np[idx_e]
                    errors_mm[ename] = float(errs_b[idx_e])

        # ------------------------------------------------------------------
        # Pass 2: Multi-way PSD Combo Expressions (sorted by combo arity!)
        # ------------------------------------------------------------------
        sorted_psd = sorted(schema.psd_rules, key=lambda r: len(r.input_control_indices))
        n_raw = schema.num_raw_controls
        for rule in sorted_psd:
            if rule.name not in expressions:
                continue
            target_np = expressions[rule.name].astype(np.float32)
            target_t = torch.tensor(target_np, dtype=torch.float32, device=self.device)

            base_ctrl = torch.zeros(C, dtype=torch.float32, device=self.device)
            for idx_in in rule.input_control_indices:
                if idx_in < n_raw:
                    base_ctrl[idx_in] = 1.0
            for prev_rule in sorted_psd:
                if prev_rule.psd_index == rule.psd_index:
                    continue
                if set(prev_rule.input_control_indices).issubset(set(rule.input_control_indices)):
                    prod = 1.0
                    for c_i, w_i in zip(prev_rule.input_control_indices, prev_rule.weights):
                        prod *= float(base_ctrl[c_i].item()) * w_i
                    base_ctrl[n_raw + prev_rule.psd_index] = prod

            jm_t = torch.tensor(joint_matrix, dtype=torch.float32, device=self.device)
            bm_t = torch.tensor(bs_matrix, dtype=torch.float32, device=self.device)
            base_jd = (jm_t @ base_ctrl).reshape(J, dof)
            base_bs = (bm_t @ base_ctrl).reshape(V, 3)

            psd_act = 1.0
            for w_i in rule.weights:
                psd_act *= float(w_i)
            psd_act = max(psd_act, 1e-6)

            jd_col, bs_col, rmse_mm = self._solve_single_psd_residual(
                v0_t, sw_t, rest_t, rest_r, inv_bind, skeleton,
                target_t, base_jd, base_bs, dof, archetype=archetype,
            )
            col = n_raw + rule.psd_index
            joint_matrix[:, col] = jd_col / psd_act
            bs_matrix[:, col] = bs_col / psd_act
            errors_mm[rule.name] = rmse_mm

        rig = OpenRigLogic(
            neutral_vertices=neutral_vertices,
            faces=faces,
            skeleton=skeleton,
            skin_weights=skin_weights,
            schema=schema,
            joint_matrix=joint_matrix,
            blendshape_matrix=bs_matrix,
        )
        return rig, errors_mm

    def _solve_single_psd_residual(
        self,
        v0_t: torch.Tensor,
        sw_t: torch.Tensor,
        rest_t: torch.Tensor,
        rest_r: torch.Tensor,
        inv_bind: torch.Tensor,
        skeleton: SkeletonSpec,
        target_t: torch.Tensor,
        base_jd: torch.Tensor,
        base_bs: torch.Tensor,
        dof: int,
        archetype: Optional[ArchetypeSpec] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        J = rest_t.shape[0]
        V = v0_t.shape[0]
        v_pre = v0_t + base_bs

        with torch.no_grad():
            wm_base = forward_kinematics(rest_t + base_jd[:, :3], rest_r + base_jd[:, 3:6], skeleton.parent_indices)
            pred_base = lbs(v_pre, sw_t, wm_base, inv_bind)
            a_np, mt_np, mr_np = self._compute_expression_joint_bounds(
                pred_base.cpu().numpy(), target_t.cpu().numpy(), sw_t.cpu().numpy(), skeleton, archetype=archetype
            )

        active = torch.tensor(a_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
        max_t = torch.tensor(mt_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
        max_r = torch.tensor(mr_np, dtype=torch.float32, device=self.device).unsqueeze(-1)

        dt = torch.zeros((J, 3), dtype=torch.float32, device=self.device, requires_grad=True)
        dr = torch.zeros((J, 3), dtype=torch.float32, device=self.device, requires_grad=True)

        if J > 1 and float(active.sum().item()) > 0:
            opt = torch.optim.Adam(
                [
                    {"params": [dt], "lr": self.cfg.joint_trans_lr},
                    {"params": [dr], "lr": self.cfg.joint_rot_lr},
                ]
            )
            for _ in range(min(40, self.cfg.joint_opt_steps)):
                opt.zero_grad()
                dt_e = torch.clamp(dt, -max_t, max_t) * active
                dr_e = torch.clamp(dr, -max_r, max_r) * active
                wm = forward_kinematics(rest_t + base_jd[:, :3] + dt_e, rest_r + base_jd[:, 3:6] + dr_e, skeleton.parent_indices)
                pred = lbs(v_pre, sw_t, wm, inv_bind)
                loss = (
                    torch.mean((pred - target_t) ** 2)
                    + self.cfg.joint_trans_l2 * torch.mean(dt_e ** 2)
                    + self.cfg.joint_rot_l2 * torch.mean(dr_e ** 2)
                )
                loss.backward()
                opt.step()
                with torch.no_grad():
                    dt.clamp_(-max_t, max_t).mul_(active)
                    dr.clamp_(-max_r, max_r).mul_(active)

        with torch.no_grad():
            dt_e = torch.clamp(dt, -max_t, max_t) * active
            dr_e = torch.clamp(dr, -max_r, max_r) * active
            wm = forward_kinematics(rest_t + base_jd[:, :3] + dt_e, rest_r + base_jd[:, 3:6] + dr_e, skeleton.parent_indices)
            pred_b = lbs(v_pre, sw_t, wm, inv_bind)
            if torch.mean((pred_b - target_t) ** 2) >= torch.mean((pred_base - target_t) ** 2) * 0.98:
                dt_e.zero_()
                dr_e.zero_()
                wm = wm_base

            if self.cfg.extract_residual_blendshapes:
                unskinned = inverse_lbs(target_t, sw_t, wm, inv_bind)
                bs_delta = unskinned - v_pre
                bs_delta = torch.where(torch.abs(bs_delta) < self.cfg.residual_bs_threshold, torch.zeros_like(bs_delta), bs_delta)
            else:
                bs_delta = torch.zeros((V, 3), dtype=torch.float32, device=self.device)

            pred_final = lbs(v_pre + bs_delta, sw_t, wm, inv_bind)
            rmse_mm = float(torch.sqrt(torch.mean((pred_final - target_t) ** 2)).item() * 1000.0)
            jd_full = torch.zeros((J, dof), dtype=torch.float32, device=self.device)
            jd_full[:, :3] = dt_e
            jd_full[:, 3:6] = dr_e
            return jd_full.reshape(-1).cpu().numpy(), bs_delta.reshape(-1).cpu().numpy(), rmse_mm

    def train_ml_corrective_layer(
        self,
        rig: OpenRigLogic,
        raw_controls_seq: np.ndarray,
        target_meshes_seq: np.ndarray,
        hidden_dim: int = 32,
        num_ml_outputs: int = 8,
        steps: int = 120,
        lr: float = 5e-3,
    ) -> float:
        """Train an optional ReLU ML corrective layer directly inside OpenRigLogic from 4D/performance frames."""
        rig = rig.to(self.device)
        n_raw = rig.schema.num_raw_controls
        n_psd = rig.schema.num_psd_controls
        V = rig.neutral_vertices.shape[0]
        J = rig.skeleton.num_joints
        dof = rig.schema.dof_per_joint

        ml_start = n_raw + n_psd
        rig.schema.ml_control_names = [f"ml_corr_{i}" for i in range(num_ml_outputs)]
        new_C = rig.schema.num_total_controls

        old_jm = rig.joint_matrix.detach()
        old_bm = rig.blendshape_matrix.detach()
        new_jm = torch.zeros((J * dof, new_C), dtype=torch.float32, device=self.device)
        new_bm = torch.zeros((V * 3, new_C), dtype=torch.float32, device=self.device)
        new_jm[:, : old_jm.shape[1]] = old_jm
        new_bm[:, : old_bm.shape[1]] = old_bm

        ml_block = RigLogicMLBlock(
            input_indices=list(range(n_raw)),
            output_indices=list(range(ml_start, ml_start + num_ml_outputs)),
            layer_dims=[n_raw, hidden_dim, num_ml_outputs],
            activations=["relu", "linear"],
        ).to(self.device)
        rig.ml_blocks.append(ml_block)

        ml_bs_basis = torch.zeros((V * 3, num_ml_outputs), dtype=torch.float32, device=self.device, requires_grad=True)
        raw_t = torch.tensor(raw_controls_seq, dtype=torch.float32, device=self.device)
        tgt_t = torch.tensor(target_meshes_seq, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            rig.joint_matrix = new_jm
            rig.blendshape_matrix = new_bm
            base_verts = rig(raw_controls=raw_t).vertices
            residual_gt = tgt_t - base_verts

        opt = torch.optim.Adam(list(ml_block.parameters()) + [ml_bs_basis], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            ml_out = ml_block(raw_t)
            pred_res = torch.matmul(ml_out, ml_bs_basis.T).reshape(-1, V, 3)
            loss = torch.mean((pred_res - residual_gt) ** 2) + 1e-4 * torch.mean(ml_bs_basis ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            new_bm[:, ml_start : ml_start + num_ml_outputs] = ml_bs_basis.detach()
            rig.blendshape_matrix = new_bm
            final_verts = rig(raw_controls=raw_t).vertices
            rmse_mm = float(torch.sqrt(torch.mean((final_verts - tgt_t) ** 2)).item() * 1000.0)
        return rmse_mm
