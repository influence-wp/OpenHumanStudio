"""Real-time control-curve animation player for OpenRigLogic (UE-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import json
import math
import numpy as np
import torch

from ..core.rig_logic import OpenRigLogic


@dataclass
class AnimationClip:
    """Generic curve-based facial/body animation clip (JSON-serializable)."""

    name: str
    fps: float
    curve_names: List[str]
    values: np.ndarray  # (T, num_curves) float32

    @property
    def num_frames(self) -> int:
        return int(self.values.shape[0])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "fps": float(self.fps),
            "curve_names": self.curve_names,
            "values": self.values.tolist(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "AnimationClip":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            fps=float(data.get("fps", 30.0)),
            curve_names=list(data["curve_names"]),
            values=np.asarray(data["values"], dtype=np.float32),
        )


class CurvePlayer:
    """Drives any custom OpenRigLogic from named GUI control curves (with optional alias mapping)."""

    def __init__(
        self,
        rig: OpenRigLogic,
        curve_alias_map: Optional[Dict[str, str]] = None,  # external_name -> rig_gui_name
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.rig = rig.to(self.device)
        self.curve_alias_map = dict(curve_alias_map or {})
        self._gui_name_to_idx = {n: i for i, n in enumerate(rig.schema.gui_control_names)}

    def map_clip_to_gui_tensor(self, clip: AnimationClip) -> torch.Tensor:
        """Align external clip curves to this rig's GUI control order."""
        T = clip.num_frames
        gui = np.zeros((T, self.rig.schema.num_gui_controls), dtype=np.float32)
        for c_i, cname in enumerate(clip.curve_names):
            target_name = self.curve_alias_map.get(cname, cname)
            if target_name in self._gui_name_to_idx:
                gui[:, self._gui_name_to_idx[target_name]] = clip.values[:, c_i]
        return torch.tensor(gui, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def evaluate_clip(self, clip: AnimationClip) -> Dict[str, np.ndarray]:
        """Evaluate all frames of an AnimationClip in one batched GPU/CPU pass."""
        gui_t = self.map_clip_to_gui_tensor(clip)
        st = self.rig(gui_controls=gui_t)
        return {
            "vertices": st.vertices.cpu().numpy(),                 # (T, V, 3)
            "world_matrices": st.world_matrices.cpu().numpy(),     # (T, J, 4, 4)
            "local_translations": st.local_translations.cpu().numpy(),
            "local_rotations_xyz": st.local_rotations_xyz.cpu().numpy(),
            "animated_maps": st.animated_maps.cpu().numpy(),       # (T, M)
        }

    @torch.no_grad()
    def evaluate_frame(self, curve_dict: Dict[str, float]) -> Dict[str, np.ndarray]:
        mapped = {self.curve_alias_map.get(k, k): v for k, v in curve_dict.items()}
        gui_t = self.rig.gui_dict_to_tensor(mapped, device=self.device)
        st = self.rig(gui_controls=gui_t)
        return {
            "vertices": st.vertices.cpu().numpy(),
            "world_matrices": st.world_matrices.cpu().numpy(),
            "animated_maps": st.animated_maps.cpu().numpy(),
        }

    def generate_rom_clip(self, frames_per_control: int = 12, fps: float = 30.0) -> AnimationClip:
        """Generate an automatic Range-of-Motion animation clip sweeping all GUI controls + combos."""
        n_gui = self.rig.schema.num_gui_controls
        g_min = self.rig.gui_min.detach().cpu().numpy()
        g_max = self.rig.gui_max.detach().cpu().numpy()
        frames: List[np.ndarray] = []

        for idx in range(n_gui):
            for f in range(frames_per_control):
                t = f / max(frames_per_control - 1, 1)
                vec = np.zeros(n_gui, dtype=np.float32)
                if g_min[idx] < 0.0 and g_max[idx] > 0.0:
                    vec[idx] = math.sin(2.0 * math.pi * t)
                else:
                    vec[idx] = g_min[idx] + (g_max[idx] - g_min[idx]) * math.sin(math.pi * t)
                frames.append(vec)

        # Add a combined multi-control performance burst at the end
        for f in range(frames_per_control):
            t = f / max(frames_per_control - 1, 1)
            vec = np.zeros(n_gui, dtype=np.float32)
            for idx in range(min(3, n_gui)):
                vec[idx] = float(g_max[idx] * math.sin(math.pi * t))
            frames.append(vec)

        return AnimationClip(
            name="auto_rom_clip",
            fps=fps,
            curve_names=list(self.rig.schema.gui_control_names),
            values=np.stack(frames, axis=0) if frames else np.zeros((1, n_gui), dtype=np.float32),
        )
