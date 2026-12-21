"""Cross-Rig Real-Time Curve Retargeter (Source Control Curves -> Custom Face GUI Curves).

Translates external facial animation control curves (e.g. MetaHuman FACS, ARKit 52, Audio2Face)
into ANY custom OpenRigLogic's private GUI curve schema in <0.5 ms via a lightweight MLP
trained on paired curve/geometry examples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch
import torch.nn as nn

from .curve_player import AnimationClip


class CurveRetargeter(nn.Module):
    """Lightweight MLP mapping source_curves (D_src,) -> target_curves (D_tgt,)."""

    def __init__(
        self,
        source_curve_names: List[str],
        target_curve_names: List[str],
        target_min: np.ndarray,
        target_max: np.ndarray,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.source_curve_names = list(source_curve_names)
        self.target_curve_names = list(target_curve_names)
        self.register_buffer("target_min", torch.tensor(target_min, dtype=torch.float32))
        self.register_buffer("target_max", torch.tensor(target_max, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(len(source_curve_names), hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, len(target_curve_names)),
        )

    def forward(self, src_curves: torch.Tensor) -> torch.Tensor:
        raw = self.net(src_curves)
        return torch.clamp(raw, self.target_min, self.target_max)

    def fit_pairs(
        self,
        source_values: np.ndarray,  # (N, D_src)
        target_values: np.ndarray,  # (N, D_tgt)
        epochs: int = 250,
        lr: float = 1e-2,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> float:
        dev = torch.device(device)
        self.to(dev)
        x = torch.tensor(source_values, dtype=torch.float32, device=dev)
        y = torch.tensor(target_values, dtype=torch.float32, device=dev)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            pred = self.net(x)
            loss = torch.mean((pred - y) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            rmse = float(torch.sqrt(torch.mean((self.forward(x) - y) ** 2)).item())
        return rmse

    @torch.no_grad()
    def retarget_clip(self, source_clip: AnimationClip) -> AnimationClip:
        """Translate a source AnimationClip into the target rig's GUI curve schema."""
        dev = self.target_min.device
        src_map = {n: i for i, n in enumerate(source_clip.curve_names)}
        x_np = np.zeros((source_clip.num_frames, len(self.source_curve_names)), dtype=np.float32)
        for i, name in enumerate(self.source_curve_names):
            if name in src_map:
                x_np[:, i] = source_clip.values[:, src_map[name]]
        x_t = torch.tensor(x_np, dtype=torch.float32, device=dev)
        y_np = self.forward(x_t).cpu().numpy()
        return AnimationClip(
            name=f"{source_clip.name}_retargeted",
            fps=source_clip.fps,
            curve_names=list(self.target_curve_names),
            values=y_np,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source_curve_names": self.source_curve_names,
                "target_curve_names": self.target_curve_names,
                "target_min": self.target_min.cpu().numpy(),
                "target_max": self.target_max.cpu().numpy(),
                "hidden_dim": self.net[0].out_features,
                "state_dict": self.state_dict(),
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CurveRetargeter":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            source_curve_names=ckpt["source_curve_names"],
            target_curve_names=ckpt["target_curve_names"],
            target_min=ckpt["target_min"],
            target_max=ckpt["target_max"],
            hidden_dim=int(ckpt["hidden_dim"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        return model
