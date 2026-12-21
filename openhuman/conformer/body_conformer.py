"""BodyConformer: Fit a trained BodyModel to an arbitrary input 3D body mesh (any topology!).

Pipeline mirrors MetaHuman BodyShapeEditor::RunPipeline:
1. Coarse uniform scale & rigid translation alignment
2. Parametric Shape (Global + Regional PCA) iterative ICP + landmark solve with Mahalanobis prior
3. Non-parametric detail refinement (vertex_deltas) with Laplacian smoothness + optional neck seam relaxation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.spatial
import torch

from ..core.body_model import BodyModel, BodyState
from ..core.volumetric_morph import adapt_neck_seam
from .alignment import (
    ConformReport,
    build_edge_pairs,
    coarse_align_to_target,
    compute_vertex_normals,
    find_icp_correspondences,
    laplacian_smoothness_loss,
)


@dataclass
class BodyConformConfig:
    icp_outer_iters: int = 8
    icp_inner_steps: int = 20
    param_lr: float = 0.05
    pose_lr: float = 0.025
    prior_weight: float = 0.02
    pose_prior_weight: float = 0.03
    landmark_weight: float = 5.0
    solve_pose: bool = True  # Jointly solve pose_rigid_* + pose_driver_* so non-A-pose inputs don't corrupt shape PCA!
    keep_conformed_pose: bool = True  # Keep custom conformed stance as new neutral baseline (NO forced Unpose!)
    refine_details: bool = True
    refine_outer_iters: int = 4
    refine_inner_steps: int = 25
    refine_lr: float = 0.0015
    laplacian_weight: float = 0.5
    delta_l2_weight: float = 0.01
    adapt_neck: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class BodyConformer:
    """Conforms a trained BodyModel to arbitrary target meshes (any topology, any custom stance!)."""

    def __init__(self, body_model: BodyModel, config: Optional[BodyConformConfig] = None):
        self.model = body_model
        self.cfg = config or BodyConformConfig()
        self.device = torch.device(self.cfg.device)
        self.model = self.model.to(self.device)
        self.edges = torch.tensor(build_edge_pairs(body_model.archetype.faces), dtype=torch.long, device=self.device)

    def conform(
        self,
        target_vertices: np.ndarray,  # (V_tgt, 3) arbitrary topology!
        target_faces: Optional[np.ndarray] = None,  # (F_tgt, 3) optional for normal filtering
        target_landmarks: Optional[Dict[str, np.ndarray]] = None,
        same_topology: bool = False,
    ) -> Tuple[BodyState, ConformReport]:
        """Fit BodyState to target_vertices (Shape + Skeleton + Pose) and preserve custom conformed stance."""
        from ..core.skinning import inverse_lbs

        arch = self.model.archetype
        tgt_v = np.asarray(target_vertices, dtype=np.float32)
        tgt_normals = compute_vertex_normals(tgt_v, target_faces) if target_faces is not None else None
        tgt_tree = scipy.spatial.cKDTree(tgt_v)

        state = self.model.create_state()
        init_v = self.model.evaluate_state(state, evaluate_pose=False)["neutral_vertices"]
        scale_est, trans_est = coarse_align_to_target(init_v, tgt_v, arch.landmarks, target_landmarks)
        state.uniform_scale = float(scale_est)

        d0, _ = tgt_tree.query(init_v * scale_est + trans_est)
        init_rmse_mm = float(np.sqrt(np.mean(d0 ** 2)) * 1000.0)

        # ------------------------------------------------------------------
        # Stage 1: Joint Parametric Shape + Skeleton + Pose (pose_rigid_* & pose_driver_*)
        # ------------------------------------------------------------------
        g = torch.zeros(self.model.num_global_modes, dtype=torch.float32, device=self.device, requires_grad=True)
        r_params = {
            k: torch.zeros(self.model.regional_mode_counts[k], dtype=torch.float32, device=self.device, requires_grad=True)
            for k in self.model.region_names
        }
        rj_params = {
            k: torch.zeros(self.model.regional_joint_mode_counts.get(k, 0), dtype=torch.float32, device=self.device, requires_grad=True)
            for k in self.model.region_names
            if self.model.regional_joint_mode_counts.get(k, 0) > 0
        }
        scale_t = torch.tensor(scale_est, dtype=torch.float32, device=self.device, requires_grad=True)
        trans_t = torch.tensor(trans_est, dtype=torch.float32, device=self.device, requires_grad=True)
        pelvis_rot_t = torch.zeros(3, dtype=torch.float32, device=self.device, requires_grad=self.cfg.solve_pose)
        n_pose = len(self.model.pose_driver_control_names)
        pose_vec_t = torch.zeros(n_pose, dtype=torch.float32, device=self.device, requires_grad=(self.cfg.solve_pose and n_pose > 0))
        pose_lo = torch.tensor(self.model.pose_driver_bounds[:, 0], dtype=torch.float32, device=self.device) if n_pose > 0 else None
        pose_hi = torch.tensor(self.model.pose_driver_bounds[:, 1], dtype=torch.float32, device=self.device) if n_pose > 0 else None

        g_std = torch.tensor(np.maximum(self.model.global_stds, 1e-3), dtype=torch.float32, device=self.device)

        lm_pairs = []
        if target_landmarks:
            for k, v_idx in arch.landmarks.items():
                if k in target_landmarks:
                    lm_pairs.append((v_idx, torch.tensor(target_landmarks[k], dtype=torch.float32, device=self.device)))

        param_groups = [
            {"params": [g, scale_t, trans_t] + list(r_params.values()) + list(rj_params.values()), "lr": self.cfg.param_lr},
        ]
        if self.cfg.solve_pose:
            pose_params = [pelvis_rot_t] + ([pose_vec_t] if n_pose > 0 else [])
            param_groups.append({"params": pose_params, "lr": self.cfg.pose_lr})
        opt = torch.optim.Adam(param_groups)
        tgt_t_full = torch.tensor(tgt_v, dtype=torch.float32, device=self.device) if same_topology else None

        def eval_current_posed() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            pr_t = self.model.pose_driver_vector_to_rotations_torch(pose_vec_t) if (self.cfg.solve_pose and n_pose > 0) else None
            pelv_t = pelvis_rot_t if self.cfg.solve_pose else None
            return self.model.evaluate_posed_torch(
                global_coeffs=g,
                regional_coeffs=r_params,
                regional_joint_coeffs=rj_params if self.model.hierarchical_mode else None,
                pose_rotations_xyz=pr_t,
                pose_rigid_pelvis_rot=pelv_t,
                pose_rigid_translation=trans_t,
                uniform_scale=scale_t,
            )

        for _ in range(self.cfg.icp_outer_iters):
            with torch.no_grad():
                cur_v = eval_current_posed()[0].cpu().numpy()
                if same_topology:
                    matched_t = tgt_t_full
                    w_t = torch.ones(len(cur_v), 1, dtype=torch.float32, device=self.device)
                else:
                    src_n = compute_vertex_normals(cur_v, arch.faces) if tgt_normals is not None else None
                    m_pts, _, w_np = find_icp_correspondences(cur_v, tgt_tree, tgt_v, src_n, tgt_normals, min_normal_dot=0.1)
                    matched_t = torch.tensor(m_pts, dtype=torch.float32, device=self.device)
                    w_t = torch.tensor(w_np, dtype=torch.float32, device=self.device).unsqueeze(-1)

            for _ in range(self.cfg.icp_inner_steps):
                opt.zero_grad()
                pred_v, _, _, _ = eval_current_posed()
                diff = (pred_v - matched_t) * w_t
                loss_icp = torch.mean(diff * diff)
                loss_prior = 0.33 * torch.mean((g / g_std) ** 2)
                for k, rv in r_params.items():
                    if rv.numel() > 0:
                        r_std = torch.tensor(np.maximum(self.model.regional_stds[k], 1e-3), dtype=torch.float32, device=self.device)
                        loss_prior = loss_prior + 1.0 * torch.mean((rv / r_std) ** 2)
                for k, rjv in rj_params.items():
                    if rjv.numel() > 0:
                        rj_std = torch.tensor(np.maximum(self.model.regional_joint_stds[k], 1e-3), dtype=torch.float32, device=self.device)
                        loss_prior = loss_prior + 1.8 * torch.mean((rjv / rj_std) ** 2)
                loss = loss_icp + self.cfg.prior_weight * 1e-4 * loss_prior
                if self.cfg.solve_pose:
                    loss_pose = torch.mean(pelvis_rot_t ** 2)
                    if n_pose > 0:
                        loss_pose = loss_pose + torch.mean(pose_vec_t ** 2)
                    loss = loss + self.cfg.pose_prior_weight * 1e-3 * loss_pose
                if lm_pairs:
                    loss_lm = sum(torch.sum((pred_v[vi] - tp) ** 2) for vi, tp in lm_pairs) / len(lm_pairs)
                    loss = loss + self.cfg.landmark_weight * loss_lm
                loss.backward()
                opt.step()
                if self.cfg.solve_pose and n_pose > 0 and pose_lo is not None and pose_hi is not None:
                    with torch.no_grad():
                        pose_vec_t.clamp_(pose_lo, pose_hi)
                        pelvis_rot_t.clamp_(-0.7, 0.7)

        with torch.no_grad():
            param_v_world, wm_posed_final, inv_bind_canon_final, canon_v_scaled = eval_current_posed()
            dp, _ = tgt_tree.query(param_v_world.cpu().numpy())
            param_rmse_mm = float(np.sqrt(np.mean(dp ** 2)) * 1000.0)

        # ------------------------------------------------------------------
        # Stage 2: Non-Parametric Detail Refinement (mapped cleanly to binding space via Inverse-LBS!)
        # ------------------------------------------------------------------
        deltas_np: Optional[np.ndarray] = None
        final_rmse_mm = param_rmse_mm
        if self.cfg.refine_details:
            base_param_t = param_v_world.detach()
            deltas = torch.zeros_like(base_param_t, requires_grad=True)
            opt_d = torch.optim.Adam([deltas], lr=self.cfg.refine_lr)

            for _ in range(self.cfg.refine_outer_iters):
                with torch.no_grad():
                    cur_v = (base_param_t + deltas).cpu().numpy()
                    if same_topology:
                        matched_t = tgt_t_full
                        w_t = torch.ones(len(cur_v), 1, dtype=torch.float32, device=self.device)
                    else:
                        src_n = compute_vertex_normals(cur_v, arch.faces) if tgt_normals is not None else None
                        m_pts, _, w_np = find_icp_correspondences(cur_v, tgt_tree, tgt_v, src_n, tgt_normals, min_normal_dot=0.15)
                        matched_t = torch.tensor(m_pts, dtype=torch.float32, device=self.device)
                        w_t = torch.tensor(w_np, dtype=torch.float32, device=self.device).unsqueeze(-1)

                for _ in range(self.cfg.refine_inner_steps):
                    opt_d.zero_grad()
                    pred_v = base_param_t + deltas
                    loss_data = torch.mean(((pred_v - matched_t) * w_t) ** 2)
                    loss_lap = laplacian_smoothness_loss(deltas, self.edges)
                    loss_l2 = torch.mean(deltas * deltas)
                    loss = loss_data + self.cfg.laplacian_weight * loss_lap + self.cfg.delta_l2_weight * loss_l2
                    loss.backward()
                    opt_d.step()

            s_val = float(scale_t.detach().item())
            refined_world = (base_param_t + deltas.detach()).cpu().numpy()
            if self.cfg.adapt_neck and arch.neck_seam_vertices:
                refined_world = adapt_neck_seam(refined_world, arch.faces, arch.neck_seam_vertices, rings=1, iterations=3, laplacian_weight=0.25)

            # Map posed detail delta back to canonical binding space via exact Inverse-LBS so subsequent
            # sculpting + animation on top of the conformed stance stays 100% distortion-free!
            with torch.no_grad():
                sw_t = self.model.base_skin_weights if self.model.hierarchical_mode else torch.tensor(arch.default_skin_weights, dtype=torch.float32, device=self.device)
                d_posed = torch.tensor((refined_world - base_param_t.cpu().numpy()) / max(s_val, 1e-4), dtype=torch.float32, device=self.device)
                if self.cfg.solve_pose and (float(torch.abs(pose_vec_t).max().item()) > 1e-4 or float(torch.abs(pelvis_rot_t).max().item()) > 1e-4):
                    v_p_unsc = (base_param_t - trans_t.detach()) / max(s_val, 1e-4)
                    # Inverse-LBS difference removes pose rotation from detail delta cleanly
                    v_rest_ref = inverse_lbs(v_p_unsc + d_posed, sw_t, wm_posed_final, inv_bind_canon_final)
                    v_rest_0 = inverse_lbs(v_p_unsc, sw_t, wm_posed_final, inv_bind_canon_final)
                    deltas_np = (v_rest_ref - v_rest_0).cpu().numpy().astype(np.float32)
                else:
                    deltas_np = d_posed.cpu().numpy().astype(np.float32)

            df, _ = tgt_tree.query(refined_world)
            final_rmse_mm = float(np.sqrt(np.mean(df ** 2)) * 1000.0)

        state.global_coeffs = g.detach().cpu().numpy()
        state.regional_coeffs = {k: v.detach().cpu().numpy() for k, v in r_params.items()}
        for k, rjv in rj_params.items():
            state.regional_joint_coeffs[k] = rjv.detach().cpu().numpy()
        state.uniform_scale = float(scale_t.detach().item())
        state.vertex_deltas = deltas_np
        state.vertex_delta_scale = 1.0
        state.pose_rigid_translation = trans_t.detach().cpu().numpy().astype(np.float32)
        state.pose_rigid_pelvis_rot = pelvis_rot_t.detach().cpu().numpy().astype(np.float32)

        # Preserve conformed custom stance as active neutral baseline (NO forced Unpose!)
        if self.cfg.solve_pose and self.cfg.keep_conformed_pose and n_pose > 0:
            with torch.no_grad():
                rot_fitted = self.model.pose_driver_vector_to_rotations_torch(pose_vec_t).cpu().numpy().astype(np.float32)
            state.conformed_pose_rotations_xyz = rot_fitted
            state.pose_blend = 0.0
        else:
            state.conformed_pose_rotations_xyz = None
            state.pose_blend = 0.0

        report = ConformReport(
            initial_rmse_mm=init_rmse_mm,
            parametric_rmse_mm=param_rmse_mm,
            final_rmse_mm=final_rmse_mm,
            estimated_scale=state.uniform_scale,
            estimated_translation=trans_t.detach().cpu().numpy(),
        )
        return state, report
