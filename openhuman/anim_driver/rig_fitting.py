"""Differentiable RigLogicFitter: Reverse-solve animation control curves from target meshes or landmarks.

Mirrors MetaHuman RigLogicFitting:
Given target deformed facial meshes (T, V, 3) or 3D landmark tracks (T, L, 3), optimizes
the custom OpenRigLogic's GUI control curves g_t subject to:
- Box bounds [gui_min, gui_max]
- L1 sparsity regularization (encourages clean, interpretable control activations)
- Temporal second-order acceleration smoothness (prevents jitter across animation frames)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ..core.rig_logic import OpenRigLogic
from .curve_player import AnimationClip


@dataclass
class RigFitConfig:
    steps: int = 120
    lr: float = 0.05
    l1_sparsity_weight: float = 1e-4
    temporal_smooth_weight: float = 5e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class RigLogicFitter:
    """Solves custom OpenRigLogic GUI curves to match target deformed meshes or 3D landmarks."""

    def __init__(self, rig: OpenRigLogic, config: Optional[RigFitConfig] = None):
        self.cfg = config or RigFitConfig()
        self.device = torch.device(self.cfg.device)
        self.rig = rig.to(self.device)

    def fit_meshes(
        self,
        target_vertices_seq: np.ndarray,  # (T, V, 3)
        vertex_weights: Optional[np.ndarray] = None,  # (V,)
        fps: float = 30.0,
        clip_name: str = "fitted_curves",
    ) -> Tuple[AnimationClip, float]:
        """Inverse-solve GUI control curves (T, num_gui) from animated target meshes (T, V, 3)."""
        tgt = torch.tensor(target_vertices_seq, dtype=torch.float32, device=self.device)
        T = tgt.shape[0]
        n_gui = self.rig.schema.num_gui_controls
        w_v = (
            torch.ones((1, tgt.shape[1], 1), dtype=torch.float32, device=self.device)
            if vertex_weights is None
            else torch.tensor(vertex_weights, dtype=torch.float32, device=self.device).reshape(1, -1, 1)
        )

        # Optimize unconstrained latent u mapped into [gui_min, gui_max] via smooth clamping
        gui = torch.zeros((T, n_gui), dtype=torch.float32, device=self.device, requires_grad=True)
        g_min = self.rig.gui_min.unsqueeze(0)
        g_max = self.rig.gui_max.unsqueeze(0)

        opt = torch.optim.Adam([gui], lr=self.cfg.lr)
        for _ in range(self.cfg.steps):
            opt.zero_grad()
            gui_clamped = torch.clamp(gui, g_min, g_max)
            st = self.rig(gui_controls=gui_clamped)
            diff = (st.vertices - tgt) * w_v
            loss_geo = torch.mean(diff * diff)
            loss_l1 = torch.mean(torch.abs(gui_clamped))
            loss = loss_geo + self.cfg.l1_sparsity_weight * loss_l1

            if T >= 3:
                accel = gui_clamped[2:] - 2.0 * gui_clamped[1:-1] + gui_clamped[:-2]
                loss = loss + self.cfg.temporal_smooth_weight * torch.mean(accel * accel)

            loss.backward()
            opt.step()
            with torch.no_grad():
                gui.clamp_(g_min, g_max)

        with torch.no_grad():
            final_gui = torch.clamp(gui, g_min, g_max)
            pred = self.rig(gui_controls=final_gui).vertices
            rmse_mm = float(torch.sqrt(torch.mean((pred - tgt) ** 2)).item() * 1000.0)

        clip = AnimationClip(
            name=clip_name,
            fps=fps,
            curve_names=list(self.rig.schema.gui_control_names),
            values=final_gui.cpu().numpy(),
        )
        return clip, rmse_mm

    def fit_landmarks(
        self,
        landmark_vertex_indices: List[int],
        target_landmarks_seq: np.ndarray,  # (T, L, 3)
        fps: float = 30.0,
        clip_name: str = "fitted_from_landmarks",
    ) -> Tuple[AnimationClip, float]:
        """Inverse-solve GUI control curves from sparse 3D facial landmark tracks (e.g. mocap / video tracker)."""
        tgt = torch.tensor(target_landmarks_seq, dtype=torch.float32, device=self.device)
        T = tgt.shape[0]
        idx_t = torch.tensor(landmark_vertex_indices, dtype=torch.long, device=self.device)
        n_gui = self.rig.schema.num_gui_controls

        gui = torch.zeros((T, n_gui), dtype=torch.float32, device=self.device, requires_grad=True)
        g_min = self.rig.gui_min.unsqueeze(0)
        g_max = self.rig.gui_max.unsqueeze(0)

        opt = torch.optim.Adam([gui], lr=self.cfg.lr)
        for _ in range(self.cfg.steps):
            opt.zero_grad()
            gui_c = torch.clamp(gui, g_min, g_max)
            pred_lm = self.rig(gui_controls=gui_c).vertices[:, idx_t, :]
            loss = torch.mean((pred_lm - tgt) ** 2) + self.cfg.l1_sparsity_weight * torch.mean(torch.abs(gui_c))
            if T >= 3:
                accel = gui_c[2:] - 2.0 * gui_c[1:-1] + gui_c[:-2]
                loss = loss + self.cfg.temporal_smooth_weight * torch.mean(accel * accel)
            loss.backward()
            opt.step()
            with torch.no_grad():
                gui.clamp_(g_min, g_max)

        with torch.no_grad():
            final_gui = torch.clamp(gui, g_min, g_max)
            pred_lm = self.rig(gui_controls=final_gui).vertices[:, idx_t, :]
            rmse_mm = float(torch.sqrt(torch.mean((pred_lm - tgt) ** 2)).item() * 1000.0)

        clip = AnimationClip(
            name=clip_name,
            fps=fps,
            curve_names=list(self.rig.schema.gui_control_names),
            values=final_gui.cpu().numpy(),
        )
        return clip, rmse_mm
