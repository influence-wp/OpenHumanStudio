"""FaceConformer: Fit a trained PatchBlendModel to an arbitrary input 3D face mesh.

Pipeline mirrors MetaHuman FaceFitting + PatchBlendModel optimization:
1. Coarse alignment (scale + translation)
2. Multi-patch similarity + regional PCA ICP/landmark solve with patch smoothness regularization
3. Non-parametric vertex detail refinement (Laplacian-regularized)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.spatial
import torch

from ..core.patch_blend_model import PatchBlendModel, PatchBlendState
from .alignment import (
    ConformReport,
    build_edge_pairs,
    coarse_align_to_target,
    compute_vertex_normals,
    find_icp_correspondences,
    laplacian_smoothness_loss,
)


@dataclass
class FaceConformConfig:
    icp_outer_iters: int = 8
    icp_inner_steps: int = 20
    param_lr: float = 0.03
    pca_prior_weight: float = 1e-4
    patch_smooth_weight: float = 0.5
    transform_reg_weight: float = 1e-2
    landmark_weight: float = 5.0
    refine_details: bool = True
    refine_outer_iters: int = 4
    refine_inner_steps: int = 25
    refine_lr: float = 0.0008
    laplacian_weight: float = 0.5
    delta_l2_weight: float = 0.01
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class FaceConformer:
    """Conforms a trained PatchBlendModel to arbitrary target face meshes."""

    def __init__(self, patch_model: PatchBlendModel, config: Optional[FaceConformConfig] = None):
        self.model = patch_model
        self.cfg = config or FaceConformConfig()
        self.device = torch.device(self.cfg.device)
        self.model = self.model.to(self.device)
        self.edges = torch.tensor(build_edge_pairs(patch_model.archetype.faces), dtype=torch.long, device=self.device)

    def conform(
        self,
        target_vertices: np.ndarray,
        target_faces: Optional[np.ndarray] = None,
        target_landmarks: Optional[Dict[str, np.ndarray]] = None,
        same_topology: bool = False,
    ) -> Tuple[PatchBlendState, ConformReport]:
        arch = self.model.archetype
        tgt_v = np.asarray(target_vertices, dtype=np.float32)
        tgt_normals = compute_vertex_normals(tgt_v, target_faces) if target_faces is not None else None
        tgt_tree = scipy.spatial.cKDTree(tgt_v)

        state = self.model.create_state()
        _, init_v = self.model.evaluate_state(state)
        scale_est, trans_est = coarse_align_to_target(init_v, tgt_v, arch.landmarks, target_landmarks)

        # Bring target into canonical model frame for clean PatchBlendState parameters
        tgt_canonical = ((tgt_v - trans_est[None, :]) / max(scale_est, 1e-5)).astype(np.float32)
        tgt_can_tree = scipy.spatial.cKDTree(tgt_canonical)
        d0, _ = tgt_can_tree.query(init_v)
        init_rmse_mm = float(np.sqrt(np.mean(d0 ** 2)) * 1000.0)

        # Optimize per-patch rotations, scales, translations, and PCA weights
        P = self.model.num_patches
        rots = [torch.zeros(3, dtype=torch.float32, device=self.device, requires_grad=True) for _ in range(P)]
        scales = [torch.tensor(1.0, dtype=torch.float32, device=self.device, requires_grad=True) for _ in range(P)]
        trans = [torch.zeros(3, dtype=torch.float32, device=self.device, requires_grad=True) for _ in range(P)]
        pws = [
            torch.zeros(p.pca_modes.shape[1], dtype=torch.float32, device=self.device, requires_grad=True)
            for p in self.model.patches
        ]
        stds = [
            torch.tensor(np.maximum(p.pca_stds, 1e-3), dtype=torch.float32, device=self.device)
            for p in self.model.patches
        ]

        lm_pairs = []
        if target_landmarks:
            for k, v_idx in arch.landmarks.items():
                if k in target_landmarks:
                    pt_can = (np.asarray(target_landmarks[k], dtype=np.float32) - trans_est) / max(scale_est, 1e-5)
                    lm_pairs.append((v_idx, torch.tensor(pt_can, dtype=torch.float32, device=self.device)))

        opt = torch.optim.Adam(rots + scales + trans + pws, lr=self.cfg.param_lr)
        tgt_t_full = torch.tensor(tgt_canonical, dtype=torch.float32, device=self.device) if same_topology else None

        for _ in range(self.cfg.icp_outer_iters):
            with torch.no_grad():
                _, cur_v_t = self.model.evaluate_packed_torch(rots, scales, trans, pws)
                cur_v = cur_v_t.cpu().numpy()
                if same_topology:
                    matched_t = tgt_t_full
                    w_t = torch.ones(len(cur_v), 1, dtype=torch.float32, device=self.device)
                else:
                    src_n = compute_vertex_normals(cur_v, arch.faces) if tgt_normals is not None else None
                    m_pts, _, w_np = find_icp_correspondences(cur_v, tgt_can_tree, tgt_canonical, src_n, tgt_normals, min_normal_dot=0.1)
                    matched_t = torch.tensor(m_pts, dtype=torch.float32, device=self.device)
                    w_t = torch.tensor(w_np, dtype=torch.float32, device=self.device).unsqueeze(-1)

            for _ in range(self.cfg.icp_inner_steps):
                opt.zero_grad()
                _, pred_v = self.model.evaluate_packed_torch(rots, scales, trans, pws)
                loss_icp = torch.mean(((pred_v - matched_t) * w_t) ** 2)
                loss_smooth = self.model.patch_smoothness_loss(rots, scales, trans, pws)
                loss_pca = sum(torch.mean((w / s) ** 2) for w, s in zip(pws, stds) if w.numel() > 0) / max(P, 1)
                loss_tr = sum(torch.mean(r * r) + (sc - 1.0) ** 2 + torch.mean(t * t) for r, sc, t in zip(rots, scales, trans)) / max(P, 1)

                loss = (
                    loss_icp
                    + self.cfg.patch_smooth_weight * loss_smooth
                    + self.cfg.pca_prior_weight * loss_pca
                    + self.cfg.transform_reg_weight * 1e-2 * loss_tr
                )
                if lm_pairs:
                    loss_lm = sum(torch.sum((pred_v[vi] - tp) ** 2) for vi, tp in lm_pairs) / len(lm_pairs)
                    loss = loss + self.cfg.landmark_weight * loss_lm
                loss.backward()
                opt.step()

        with torch.no_grad():
            _, param_v_t = self.model.evaluate_packed_torch(rots, scales, trans, pws)
            dp, _ = tgt_can_tree.query(param_v_t.cpu().numpy())
            param_rmse_mm = float(np.sqrt(np.mean(dp ** 2)) * 1000.0)

        # Stage 2: Non-parametric detail refinement
        deltas_np: Optional[np.ndarray] = None
        final_rmse_mm = param_rmse_mm
        if self.cfg.refine_details:
            base_v = param_v_t.detach()
            deltas = torch.zeros_like(base_v, requires_grad=True)
            opt_d = torch.optim.Adam([deltas], lr=self.cfg.refine_lr)

            for _ in range(self.cfg.refine_outer_iters):
                with torch.no_grad():
                    cur_v = (base_v + deltas).cpu().numpy()
                    if same_topology:
                        matched_t = tgt_t_full
                        w_t = torch.ones(len(cur_v), 1, dtype=torch.float32, device=self.device)
                    else:
                        src_n = compute_vertex_normals(cur_v, arch.faces) if tgt_normals is not None else None
                        m_pts, _, w_np = find_icp_correspondences(cur_v, tgt_can_tree, tgt_canonical, src_n, tgt_normals, min_normal_dot=0.15)
                        matched_t = torch.tensor(m_pts, dtype=torch.float32, device=self.device)
                        w_t = torch.tensor(w_np, dtype=torch.float32, device=self.device).unsqueeze(-1)

                for _ in range(self.cfg.refine_inner_steps):
                    opt_d.zero_grad()
                    pred_v = base_v + deltas
                    loss = (
                        torch.mean(((pred_v - matched_t) * w_t) ** 2)
                        + self.cfg.laplacian_weight * laplacian_smoothness_loss(deltas, self.edges)
                        + self.cfg.delta_l2_weight * torch.mean(deltas * deltas)
                    )
                    loss.backward()
                    opt_d.step()

            deltas_np = deltas.detach().cpu().numpy()
            df, _ = tgt_can_tree.query((base_v + deltas.detach()).cpu().numpy())
            final_rmse_mm = float(np.sqrt(np.mean(df ** 2)) * 1000.0)

        state.rotations_xyz = [r.detach().cpu().numpy() for r in rots]
        state.scales = [float(s.detach().item()) for s in scales]
        state.translations = [t.detach().cpu().numpy() for t in trans]
        state.pca_weights = [w.detach().cpu().numpy() for w in pws]
        state.vertex_deltas = deltas_np
        state.vertex_delta_scale = 1.0

        report = ConformReport(
            initial_rmse_mm=init_rmse_mm,
            parametric_rmse_mm=param_rmse_mm,
            final_rmse_mm=final_rmse_mm,
            estimated_scale=float(scale_est),
            estimated_translation=trans_est,
        )
        return state, report
