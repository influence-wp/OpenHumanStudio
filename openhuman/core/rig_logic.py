"""OpenRigLogic: Topology- & skeleton-agnostic differentiable RigLogic engine.

Reproduces MetaHuman's complete control-curve evaluation graph outside UE:
    GUI Controls (animation curves / sliders)
      -> Piecewise Linear Mapping -> Raw Controls
      -> RBF Pose Solvers + ReLU ML Networks + PSD Product Combinations -> Total Controls
      -> Sparse/Dense JointMatrix (+ TwistSwing) + BlendshapeMatrix + AnimatedMaps
      -> Differentiable LBS -> Final Deformed Mesh + Joint Transforms + Wrinkle Weights
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch
import torch.nn as nn

from .skinning import (
    RBFLogicLayer,
    TwistSwingLayer,
    compute_bind_matrices,
    forward_kinematics,
    lbs,
)
from .specs import RigSchema, SkeletonSpec


@dataclass
class RigLogicState:
    """Outputs of a single OpenRigLogic evaluation."""

    vertices: torch.Tensor  # (..., V, 3)
    blendshape_vertices: torch.Tensor  # (..., V, 3) pre-skinning
    world_matrices: torch.Tensor  # (..., J, 4, 4)
    local_translations: torch.Tensor  # (..., J, 3)
    local_rotations_xyz: torch.Tensor  # (..., J, 3)
    raw_controls: torch.Tensor  # (..., num_raw)
    total_controls: torch.Tensor  # (..., num_total)
    animated_maps: torch.Tensor  # (..., num_maps)


class RigLogicMLBlock(nn.Module):
    """Lightweight feedforward MLP layer (mirrors RigLogicMLNetwork in RigLogic.cpp)."""

    def __init__(
        self,
        input_indices: List[int],
        output_indices: List[int],
        layer_dims: List[int],
        activations: Optional[List[str]] = None,
    ):
        super().__init__()
        self.input_indices = list(input_indices)
        self.output_indices = list(output_indices)
        self.activations = activations or (["relu"] * (len(layer_dims) - 2) + ["linear"])
        self.layers = nn.ModuleList(
            [nn.Linear(layer_dims[i], layer_dims[i + 1]) for i in range(len(layer_dims) - 1)]
        )
        # Small initialization so corrective ML starts near zero
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, controls: torch.Tensor) -> torch.Tensor:
        x = controls[..., self.input_indices]
        for layer, act in zip(self.layers, self.activations):
            x = layer(x)
            if act == "relu":
                x = torch.relu(x)
            elif act == "tanh":
                x = torch.tanh(x)
            elif act == "linear":
                pass
            else:
                raise ValueError(f"Unsupported activation: {act}")
        return x

    def to_dict(self) -> Dict:
        return {
            "input_indices": self.input_indices,
            "output_indices": self.output_indices,
            "activations": self.activations,
            "weights": [l.weight.detach().cpu().numpy().tolist() for l in self.layers],
            "biases": [l.bias.detach().cpu().numpy().tolist() for l in self.layers],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "RigLogicMLBlock":
        weights = [np.asarray(w, dtype=np.float32) for w in data["weights"]]
        biases = [np.asarray(b, dtype=np.float32) for b in data["biases"]]
        dims = [weights[0].shape[1]] + [w.shape[0] for w in weights]
        block = cls(data["input_indices"], data["output_indices"], dims, data.get("activations"))
        with torch.no_grad():
            for layer, w, b in zip(block.layers, weights, biases):
                layer.weight.copy_(torch.tensor(w, dtype=torch.float32))
                layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
        return block


class OpenRigLogic(nn.Module):
    """Differentiable, UE-free RigLogic evaluator for any custom mesh & skeleton."""

    def __init__(
        self,
        neutral_vertices: np.ndarray,  # (V, 3)
        faces: np.ndarray,  # (F, 3)
        skeleton: SkeletonSpec,
        skin_weights: np.ndarray,  # (V, J)
        schema: RigSchema,
        joint_matrix: Optional[np.ndarray] = None,  # (J * dof, total_controls)
        blendshape_matrix: Optional[np.ndarray] = None,  # (V * 3, total_controls)
        ml_blocks: Optional[List[RigLogicMLBlock]] = None,
    ):
        super().__init__()
        self.skeleton = skeleton
        self.schema = schema
        self.faces = faces.astype(np.int32)

        V = neutral_vertices.shape[0]
        J = skeleton.num_joints
        C = schema.num_total_controls
        dof = schema.dof_per_joint

        self.register_buffer("neutral_vertices", torch.tensor(neutral_vertices, dtype=torch.float32))
        self.register_buffer("rest_t", torch.tensor(skeleton.rest_local_translations, dtype=torch.float32))
        self.register_buffer("rest_r", torch.tensor(skeleton.rest_local_rotations_xyz, dtype=torch.float32))
        self.register_buffer("skin_weights", torch.tensor(skin_weights, dtype=torch.float32))

        bind, inv_bind = compute_bind_matrices(self.rest_t, self.rest_r, skeleton.parent_indices)
        self.register_buffer("bind_matrices", bind)
        self.register_buffer("inv_bind_matrices", inv_bind)

        jm = np.zeros((J * dof, C), dtype=np.float32) if joint_matrix is None else joint_matrix.astype(np.float32)
        bm = np.zeros((V * 3, C), dtype=np.float32) if blendshape_matrix is None else blendshape_matrix.astype(np.float32)
        self.register_buffer("joint_matrix", torch.tensor(jm, dtype=torch.float32))
        self.register_buffer("blendshape_matrix", torch.tensor(bm, dtype=torch.float32))

        self.rbf_layer = RBFLogicLayer(schema.rbf_solvers)
        self.twist_swing_layer = TwistSwingLayer(schema.twist_swings)
        self.ml_blocks = nn.ModuleList(ml_blocks or [])

        # Precompute GUI control bounds [min, max] from gui_to_raw_rules
        gui_min = np.full(schema.num_gui_controls, 1e6, dtype=np.float32)
        gui_max = np.full(schema.num_gui_controls, -1e6, dtype=np.float32)
        for rule in schema.gui_to_raw_rules:
            lo, hi = (rule.from_val, rule.to_val) if rule.from_val <= rule.to_val else (rule.to_val, rule.from_val)
            gui_min[rule.gui_index] = min(gui_min[rule.gui_index], lo)
            gui_max[rule.gui_index] = max(gui_max[rule.gui_index], hi)
        gui_min = np.where(gui_min > 1e5, 0.0, gui_min)
        gui_max = np.where(gui_max < -1e5, 1.0, gui_max)
        self.register_buffer("gui_min", torch.tensor(gui_min, dtype=torch.float32))
        self.register_buffer("gui_max", torch.tensor(gui_max, dtype=torch.float32))

    def update_bind_pose(
        self,
        new_neutral_vertices: np.ndarray | torch.Tensor,
        new_rest_t: np.ndarray | torch.Tensor,
        new_rest_r: np.ndarray | torch.Tensor,
        new_skin_weights: Optional[np.ndarray | torch.Tensor] = None,
    ) -> None:
        """Update neutral geometry, skeleton bind pose, and optional skinning weights in-place."""
        dev = self.neutral_vertices.device
        with torch.no_grad():
            self.neutral_vertices.copy_(torch.as_tensor(new_neutral_vertices, dtype=torch.float32, device=dev))
            self.rest_t.copy_(torch.as_tensor(new_rest_t, dtype=torch.float32, device=dev))
            self.rest_r.copy_(torch.as_tensor(new_rest_r, dtype=torch.float32, device=dev))
            if new_skin_weights is not None:
                self.skin_weights.copy_(torch.as_tensor(new_skin_weights, dtype=torch.float32, device=dev))
            bind, inv_bind = compute_bind_matrices(self.rest_t, self.rest_r, self.skeleton.parent_indices)
            self.bind_matrices.copy_(bind)
            self.inv_bind_matrices.copy_(inv_bind)
        self.skeleton.rest_local_translations = self.rest_t.detach().cpu().numpy()
        self.skeleton.rest_local_rotations_xyz = self.rest_r.detach().cpu().numpy()

    def evaluate_raw_controls(self, gui_controls: torch.Tensor) -> torch.Tensor:
        """Piecewise linear GUI -> Raw mapping (differentiable, mirrors RigLogic::EvaluateRawControls)."""
        batch_shape = gui_controls.shape[:-1]
        raw = torch.zeros(
            *batch_shape,
            self.schema.num_raw_controls,
            dtype=gui_controls.dtype,
            device=gui_controls.device,
        )
        if not self.schema.gui_to_raw_rules:
            # Identity fallback if schema has 1:1 raw controls
            n = min(gui_controls.shape[-1], self.schema.num_raw_controls)
            raw[..., :n] = gui_controls[..., :n]
            return raw

        for rule in self.schema.gui_to_raw_rules:
            val = gui_controls[..., rule.gui_index]
            lo, hi = (rule.from_val, rule.to_val) if rule.from_val <= rule.to_val else (rule.to_val, rule.from_val)
            range_start = self.gui_min[rule.gui_index]
            range_end = self.gui_max[rule.gui_index]

            in_seg = (val >= lo) & (val < hi)
            below = (lo == range_start) & (val < lo)
            above = (hi == range_end) & (val >= hi)

            # Keep straight-through slope gradient even at bounds (matches RigLogic.cpp L723-729!)
            clamped_val = torch.where(below, torch.full_like(val, lo), torch.where(above, torch.full_like(val, hi), val))
            active = in_seg | below | above
            contrib = torch.where(active, rule.slope * clamped_val + rule.cut, torch.zeros_like(val))
            raw[..., rule.raw_index] = raw[..., rule.raw_index] + contrib
        return raw

    def evaluate_total_controls(
        self,
        raw_controls: torch.Tensor,
        external_joint_deltas_rot: Optional[torch.Tensor] = None,
        ml_mask_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute full control vector [raw, psd, ml, rbf] (mirrors RigLogic::EvaluatePSD)."""
        batch_shape = raw_controls.shape[:-1]
        n_raw = self.schema.num_raw_controls
        n_psd = self.schema.num_psd_controls
        n_ml = self.schema.num_ml_controls
        n_rbf = self.schema.num_rbf_controls

        # Build sequentially without in-place autograd violations
        # 1) RBF controls (driven by external pose joint rotations if provided)
        if n_rbf > 0:
            if external_joint_deltas_rot is not None:
                rbf_ctrl = self.rbf_layer(external_joint_deltas_rot)
            else:
                rbf_ctrl = torch.zeros(*batch_shape, n_rbf, dtype=raw_controls.dtype, device=raw_controls.device)
        else:
            rbf_ctrl = torch.zeros(*batch_shape, 0, dtype=raw_controls.dtype, device=raw_controls.device)

        # 2) ML controls (can read from raw & rbf)
        pre_ml = torch.cat(
            [
                raw_controls,
                torch.zeros(*batch_shape, n_psd + n_ml, dtype=raw_controls.dtype, device=raw_controls.device),
                rbf_ctrl,
            ],
            dim=-1,
        )
        if n_ml > 0 and len(self.ml_blocks) > 0:
            ml_ctrl = torch.zeros(*batch_shape, n_ml, dtype=raw_controls.dtype, device=raw_controls.device)
            ml_offset = n_raw + n_psd
            for idx, block in enumerate(self.ml_blocks):
                w = ml_mask_weights[idx] if (ml_mask_weights is not None and idx < len(ml_mask_weights)) else 1.0
                block_out = block(pre_ml) * w
                out_local = [oi - ml_offset for oi in block.output_indices]
                ml_ctrl = ml_ctrl.clone()
                ml_ctrl[..., out_local] = block_out
        else:
            ml_ctrl = torch.zeros(*batch_shape, n_ml, dtype=raw_controls.dtype, device=raw_controls.device)

        # 3) PSD product combinations (can read raw, ml, rbf)
        pre_psd = torch.cat(
            [
                raw_controls,
                torch.zeros(*batch_shape, n_psd, dtype=raw_controls.dtype, device=raw_controls.device),
                ml_ctrl,
                rbf_ctrl,
            ],
            dim=-1,
        )
        if n_psd > 0:
            psd_vals: List[torch.Tensor] = [
                torch.zeros(batch_shape, dtype=raw_controls.dtype, device=raw_controls.device)
                for _ in range(n_psd)
            ]
            for rule in self.schema.psd_rules:
                prod = torch.ones(batch_shape, dtype=raw_controls.dtype, device=raw_controls.device)
                for c_idx, w in zip(rule.input_control_indices, rule.weights):
                    prod = prod * (torch.clamp(pre_psd[..., c_idx], 0.0, 1.0) * w)
                psd_vals[rule.psd_index] = prod
            psd_ctrl = torch.stack(psd_vals, dim=-1)
        else:
            psd_ctrl = torch.zeros(*batch_shape, 0, dtype=raw_controls.dtype, device=raw_controls.device)

        return torch.cat([raw_controls, psd_ctrl, ml_ctrl, rbf_ctrl], dim=-1)

    def evaluate_animated_maps(self, total_controls: torch.Tensor) -> torch.Tensor:
        """Evaluate animated wrinkle/tension map weights in [0, 1]."""
        n_maps = len(self.schema.animated_map_names)
        batch_shape = total_controls.shape[:-1]
        maps = torch.zeros(*batch_shape, n_maps, dtype=total_controls.dtype, device=total_controls.device)
        for rule in self.schema.animated_map_rules:
            val = total_controls[..., rule.input_control_index]
            active = (val > rule.from_val) & (val <= rule.to_val)
            contrib = torch.where(active, rule.slope * val + rule.cut, torch.zeros_like(val))
            maps[..., rule.output_map_index] = maps[..., rule.output_map_index] + contrib
        return torch.clamp(maps, 0.0, 1.0)

    def forward(
        self,
        gui_controls: Optional[torch.Tensor] = None,
        raw_controls: Optional[torch.Tensor] = None,
        external_joint_deltas_t: Optional[torch.Tensor] = None,
        external_joint_deltas_rot: Optional[torch.Tensor] = None,
        extra_vertex_deltas: Optional[torch.Tensor] = None,
        joint_gain: float = 1.0,
        bs_gain: float = 1.0,
        psd_gain: float = 1.0,
        skin_weights_override: Optional[torch.Tensor] = None,
    ) -> RigLogicState:
        """Run full differentiable RigLogic forward pass with independent Joint / BS / PSD / Skinning modal control.

        Supply either gui_controls (..., num_gui) or raw_controls (..., num_raw).
        - joint_gain=0.0 isolates pure Blendshape deformation;
        - bs_gain=0.0 isolates pure Skeleton/Joint deformation;
        - psd_gain=0.0 disables corrective PSD combinations for diagnostic comparison.
        """
        if raw_controls is None:
            if gui_controls is None:
                raw_controls = torch.zeros(
                    self.schema.num_raw_controls,
                    dtype=self.neutral_vertices.dtype,
                    device=self.neutral_vertices.device,
                )
            else:
                raw_controls = self.evaluate_raw_controls(gui_controls)

        total_controls = self.evaluate_total_controls(raw_controls, external_joint_deltas_rot)
        if psd_gain != 1.0 and self.schema.num_psd_controls > 0:
            n_raw = self.schema.num_raw_controls
            n_psd = self.schema.num_psd_controls
            total_controls = torch.cat(
                [
                    total_controls[..., :n_raw],
                    total_controls[..., n_raw : n_raw + n_psd] * float(psd_gain),
                    total_controls[..., n_raw + n_psd :],
                ],
                dim=-1,
            )

        # 1) Blendshapes (pre-skinning, scaled by bs_gain)
        V = self.neutral_vertices.shape[0]
        if bs_gain != 0.0:
            bs_delta = torch.matmul(total_controls, self.blendshape_matrix.T).reshape(*total_controls.shape[:-1], V, 3) * float(bs_gain)
            bs_verts = self.neutral_vertices + bs_delta
        else:
            bs_verts = self.neutral_vertices.expand(*total_controls.shape[:-1], V, 3) if total_controls.dim() > 1 else self.neutral_vertices
        if extra_vertex_deltas is not None:
            bs_verts = bs_verts + extra_vertex_deltas

        # 2) Joint deltas from JointMatrix (scaled by joint_gain) + external driver pose + TwistSwing
        J = self.skeleton.num_joints
        dof = self.schema.dof_per_joint
        if joint_gain != 0.0:
            j_deltas = torch.matmul(total_controls, self.joint_matrix.T).reshape(*total_controls.shape[:-1], J, dof) * float(joint_gain)
        else:
            j_deltas = torch.zeros(*total_controls.shape[:-1], J, dof, dtype=total_controls.dtype, device=total_controls.device)
        delta_t = j_deltas[..., :3]
        delta_r = j_deltas[..., 3:6]
        if external_joint_deltas_t is not None:
            delta_t = delta_t + external_joint_deltas_t
        if external_joint_deltas_rot is not None:
            delta_r = delta_r + external_joint_deltas_rot

        delta_r = self.twist_swing_layer(delta_r)

        local_t = self.rest_t + delta_t
        local_r = self.rest_r + delta_r
        local_s = (1.0 + j_deltas[..., 6:9]) if self.schema.with_joint_scaling else None

        world_mats = forward_kinematics(local_t, local_r, self.skeleton.parent_indices, local_s)

        # 3) LBS Skinning (with optional adaptive/modal skin weights override)
        sw = self.skin_weights if skin_weights_override is None else skin_weights_override
        final_verts = lbs(bs_verts, sw, world_mats, self.inv_bind_matrices)

        # 4) Animated Maps (wrinkle masks)
        anim_maps = self.evaluate_animated_maps(total_controls)

        return RigLogicState(
            vertices=final_verts,
            blendshape_vertices=bs_verts,
            world_matrices=world_mats,
            local_translations=local_t,
            local_rotations_xyz=local_r,
            raw_controls=raw_controls,
            total_controls=total_controls,
            animated_maps=anim_maps,
        )

    def gui_dict_to_tensor(self, curve_dict: Dict[str, float], device: Optional[torch.device] = None) -> torch.Tensor:
        """Convert {gui_control_name: float} dict into ordered GUI tensor."""
        dev = device or self.neutral_vertices.device
        vec = torch.zeros(self.schema.num_gui_controls, dtype=torch.float32, device=dev)
        name_to_idx = {n: i for i, n in enumerate(self.schema.gui_control_names)}
        for k, v in curve_dict.items():
            if k in name_to_idx:
                vec[name_to_idx[k]] = float(v)
        return vec

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "OpenRigLogic-1.0",
            "skeleton": self.skeleton.to_dict(),
            "schema": self.schema.to_dict(),
            "ml_blocks": [b.to_dict() for b in self.ml_blocks],
        }
        (out_dir / "rig_logic.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        np.savez_compressed(
            out_dir / "rig_matrices.npz",
            neutral_vertices=self.neutral_vertices.detach().cpu().numpy(),
            faces=self.faces,
            skin_weights=self.skin_weights.detach().cpu().numpy(),
            joint_matrix=self.joint_matrix.detach().cpu().numpy(),
            blendshape_matrix=self.blendshape_matrix.detach().cpu().numpy(),
        )
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> "OpenRigLogic":
        in_dir = Path(directory)
        meta = json.loads((in_dir / "rig_logic.json").read_text(encoding="utf-8"))
        arr = np.load(in_dir / "rig_matrices.npz")
        ml_blocks = [RigLogicMLBlock.from_dict(b) for b in meta.get("ml_blocks", [])]
        return cls(
            neutral_vertices=arr["neutral_vertices"],
            faces=arr["faces"],
            skeleton=SkeletonSpec.from_dict(meta["skeleton"]),
            skin_weights=arr["skin_weights"],
            schema=RigSchema.from_dict(meta["schema"]),
            joint_matrix=arr["joint_matrix"],
            blendshape_matrix=arr["blendshape_matrix"],
            ml_blocks=ml_blocks,
        )
