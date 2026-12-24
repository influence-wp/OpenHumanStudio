"""Topology- and skeleton-agnostic schema definitions (MetaHuman-inspired, pluggable data).

Every algorithm in OpenHumanStudio reads topology, joint hierarchy, region masks,
measurement contours, and RigLogic control graphs from these schemas rather than
hardcoding any vertex counts, joint names, or curve names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import numpy as np


@dataclass
class SkeletonSpec:
    """Custom skeleton definition supporting Core, Surface, and Dependent joints."""

    joint_names: List[str]
    parent_indices: List[int]  # -1 for root
    rest_local_translations: np.ndarray  # (J, 3) float32
    rest_local_rotations_xyz: np.ndarray  # (J, 3) float32 radians
    core_joint_indices: List[int] = field(default_factory=list)
    surface_joint_vertex_map: Dict[int, int] = field(default_factory=dict)  # joint_idx -> vertex_idx
    dependent_joint_indices: List[int] = field(default_factory=list)
    aim_vertex_targets: Dict[str, int] = field(default_factory=dict)  # leaf joint_name -> aim vertex_idx
    aim_joint_targets: Dict[str, List[str]] = field(default_factory=dict)  # joint_name -> [child joint names]

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def is_bd_corrective(self, index: int) -> bool:
        # Native twist and terminal helpers share the prefix but retain their original roles.
        name = self.joint_names[index].lower()
        return name.startswith("bd_") and "_twist" not in name and "_null" not in name

    def joint_index(self, name: str) -> int:
        return self.joint_names.index(name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "joint_names": self.joint_names,
            "parent_indices": [int(p) for p in self.parent_indices],
            "rest_local_translations": self.rest_local_translations.tolist(),
            "rest_local_rotations_xyz": self.rest_local_rotations_xyz.tolist(),
            "core_joint_indices": [int(i) for i in self.core_joint_indices],
            "surface_joint_vertex_map": {str(k): int(v) for k, v in self.surface_joint_vertex_map.items()},
            "dependent_joint_indices": [int(i) for i in self.dependent_joint_indices],
            "aim_vertex_targets": {k: int(v) for k, v in self.aim_vertex_targets.items()},
            "aim_joint_targets": self.aim_joint_targets,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkeletonSpec":
        return cls(
            joint_names=list(data["joint_names"]),
            parent_indices=[int(p) for p in data["parent_indices"]],
            rest_local_translations=np.asarray(data["rest_local_translations"], dtype=np.float32),
            rest_local_rotations_xyz=np.asarray(data["rest_local_rotations_xyz"], dtype=np.float32),
            core_joint_indices=[int(i) for i in data.get("core_joint_indices", [])],
            surface_joint_vertex_map={int(k): int(v) for k, v in data.get("surface_joint_vertex_map", {}).items()},
            dependent_joint_indices=[int(i) for i in data.get("dependent_joint_indices", [])],
            aim_vertex_targets={k: int(v) for k, v in data.get("aim_vertex_targets", {}).items()},
            aim_joint_targets=dict(data.get("aim_joint_targets", {})),
        )


@dataclass
class TwistSwingSpec:
    """Swing-twist decomposition rule (mirrors MetaHuman TwistSwingLogic)."""

    name: str
    driver_joint: int
    twist_axis: str = "x"  # "x", "y", or "z"
    output_joints: List[int] = field(default_factory=list)
    twist_weights: List[float] = field(default_factory=list)
    swing_weights: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "driver_joint": int(self.driver_joint),
            "twist_axis": self.twist_axis,
            "output_joints": [int(j) for j in self.output_joints],
            "twist_weights": [float(w) for w in self.twist_weights],
            "swing_weights": [float(w) for w in self.swing_weights],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TwistSwingSpec":
        return cls(
            name=data["name"],
            driver_joint=int(data["driver_joint"]),
            twist_axis=data.get("twist_axis", "x"),
            output_joints=[int(j) for j in data.get("output_joints", [])],
            twist_weights=[float(w) for w in data.get("twist_weights", [])],
            swing_weights=[float(w) for w in data.get("swing_weights", [])],
        )


@dataclass
class RBFSolverSpec:
    """Quaternion-driven RBF solver rule (mirrors MetaHuman RBFLogic)."""

    name: str
    driver_joint_indices: List[int]  # 1 or more driver joints
    pose_names: List[str]
    target_quaternions: np.ndarray  # (P, D, 4) xyzw unit quaternions per pose & driver
    pose_control_indices: List[int]  # indices into rbf_pose_controls vector
    radius: float = 0.785398  # ~45 deg in radians (geodesic)
    kernel: str = "gaussian"  # "gaussian", "linear", "cubic", "quintic"
    solver_type: str = "interpolative"  # "additive" or "interpolative"
    automatic_radius: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "driver_joint_indices": [int(i) for i in self.driver_joint_indices],
            "pose_names": list(self.pose_names),
            "target_quaternions": self.target_quaternions.tolist(),
            "pose_control_indices": [int(i) for i in self.pose_control_indices],
            "radius": float(self.radius),
            "kernel": self.kernel,
            "solver_type": self.solver_type,
            "automatic_radius": bool(self.automatic_radius),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RBFSolverSpec":
        return cls(
            name=data["name"],
            driver_joint_indices=[int(i) for i in data["driver_joint_indices"]],
            pose_names=list(data["pose_names"]),
            target_quaternions=np.asarray(data["target_quaternions"], dtype=np.float32),
            pose_control_indices=[int(i) for i in data["pose_control_indices"]],
            radius=float(data.get("radius", 0.785398)),
            kernel=data.get("kernel", "gaussian"),
            solver_type=data.get("solver_type", "interpolative"),
            automatic_radius=bool(data.get("automatic_radius", True)),
        )


@dataclass
class GuiToRawRule:
    """Piecewise linear rule: output[raw] += slope * gui[in] + cut for from <= val < to."""

    gui_index: int
    raw_index: int
    from_val: float
    to_val: float
    slope: float
    cut: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gui_index": int(self.gui_index),
            "raw_index": int(self.raw_index),
            "from_val": float(self.from_val),
            "to_val": float(self.to_val),
            "slope": float(self.slope),
            "cut": float(self.cut),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuiToRawRule":
        return cls(
            gui_index=int(data["gui_index"]),
            raw_index=int(data["raw_index"]),
            from_val=float(data["from_val"]),
            to_val=float(data["to_val"]),
            slope=float(data["slope"]),
            cut=float(data["cut"]),
        )


@dataclass
class PSDRule:
    """Product-combination corrective rule: psd[out] = prod_i clamp(ctrl[in_i], 0, 1) * weight_i."""

    name: str
    psd_index: int  # 0-based index within PSD block
    input_control_indices: List[int]  # indices into [raw, psd, ml, rbf]
    weights: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "psd_index": int(self.psd_index),
            "input_control_indices": [int(i) for i in self.input_control_indices],
            "weights": [float(w) for w in self.weights],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PSDRule":
        return cls(
            name=data["name"],
            psd_index=int(data["psd_index"]),
            input_control_indices=[int(i) for i in data["input_control_indices"]],
            weights=[float(w) for w in data["weights"]],
        )


@dataclass
class AnimatedMapRule:
    """Piecewise linear animated wrinkle map rule (mirrors RigLogic::EvaluateAnimatedMaps)."""

    map_name: str
    input_control_index: int
    output_map_index: int
    from_val: float
    to_val: float
    slope: float
    cut: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "map_name": self.map_name,
            "input_control_index": int(self.input_control_index),
            "output_map_index": int(self.output_map_index),
            "from_val": float(self.from_val),
            "to_val": float(self.to_val),
            "slope": float(self.slope),
            "cut": float(self.cut),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnimatedMapRule":
        return cls(
            map_name=data["map_name"],
            input_control_index=int(data["input_control_index"]),
            output_map_index=int(data["output_map_index"]),
            from_val=float(data["from_val"]),
            to_val=float(data["to_val"]),
            slope=float(data["slope"]),
            cut=float(data["cut"]),
        )


@dataclass
class RigSchema:
    """Declarative RigLogic control graph shared across all characters of an archetype."""

    gui_control_names: List[str] = field(default_factory=list)
    raw_control_names: List[str] = field(default_factory=list)
    gui_to_raw_rules: List[GuiToRawRule] = field(default_factory=list)
    psd_rules: List[PSDRule] = field(default_factory=list)
    ml_control_names: List[str] = field(default_factory=list)
    rbf_solvers: List[RBFSolverSpec] = field(default_factory=list)
    twist_swings: List[TwistSwingSpec] = field(default_factory=list)
    animated_map_names: List[str] = field(default_factory=list)
    animated_map_rules: List[AnimatedMapRule] = field(default_factory=list)
    with_joint_scaling: bool = False

    @property
    def num_gui_controls(self) -> int:
        return len(self.gui_control_names)

    @property
    def num_raw_controls(self) -> int:
        return len(self.raw_control_names)

    @property
    def num_psd_controls(self) -> int:
        return len(self.psd_rules)

    @property
    def num_ml_controls(self) -> int:
        return len(self.ml_control_names)

    @property
    def num_rbf_controls(self) -> int:
        if not self.rbf_solvers:
            return 0
        return max((max(s.pose_control_indices, default=-1) for s in self.rbf_solvers), default=-1) + 1

    @property
    def num_total_controls(self) -> int:
        return self.num_raw_controls + self.num_psd_controls + self.num_ml_controls + self.num_rbf_controls

    @property
    def dof_per_joint(self) -> int:
        return 9 if self.with_joint_scaling else 6

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gui_control_names": list(self.gui_control_names),
            "raw_control_names": list(self.raw_control_names),
            "gui_to_raw_rules": [r.to_dict() for r in self.gui_to_raw_rules],
            "psd_rules": [r.to_dict() for r in self.psd_rules],
            "ml_control_names": list(self.ml_control_names),
            "rbf_solvers": [s.to_dict() for s in self.rbf_solvers],
            "twist_swings": [t.to_dict() for t in self.twist_swings],
            "animated_map_names": list(self.animated_map_names),
            "animated_map_rules": [r.to_dict() for r in self.animated_map_rules],
            "with_joint_scaling": bool(self.with_joint_scaling),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigSchema":
        return cls(
            gui_control_names=list(data.get("gui_control_names", [])),
            raw_control_names=list(data.get("raw_control_names", [])),
            gui_to_raw_rules=[GuiToRawRule.from_dict(r) for r in data.get("gui_to_raw_rules", [])],
            psd_rules=[PSDRule.from_dict(r) for r in data.get("psd_rules", [])],
            ml_control_names=list(data.get("ml_control_names", [])),
            rbf_solvers=[RBFSolverSpec.from_dict(s) for s in data.get("rbf_solvers", [])],
            twist_swings=[TwistSwingSpec.from_dict(t) for t in data.get("twist_swings", [])],
            animated_map_names=list(data.get("animated_map_names", [])),
            animated_map_rules=[AnimatedMapRule.from_dict(r) for r in data.get("animated_map_rules", [])],
            with_joint_scaling=bool(data.get("with_joint_scaling", False)),
        )


@dataclass
class PatchSpec:
    """A soft-weighted anatomical region or facial patch."""

    name: str
    vertex_indices: np.ndarray  # (K,) int32
    weights: np.ndarray  # (K,) float32 in [0, 1]
    symmetric_partner: Optional[str] = None
    gizmo_vertex_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "vertex_indices": self.vertex_indices.tolist(),
            "weights": self.weights.tolist(),
            "symmetric_partner": self.symmetric_partner,
            "gizmo_vertex_index": int(self.gizmo_vertex_index) if self.gizmo_vertex_index is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatchSpec":
        return cls(
            name=data["name"],
            vertex_indices=np.asarray(data["vertex_indices"], dtype=np.int32),
            weights=np.asarray(data["weights"], dtype=np.float32),
            symmetric_partner=data.get("symmetric_partner"),
            gizmo_vertex_index=data.get("gizmo_vertex_index"),
        )


@dataclass
class MeasurementContourSpec:
    """Extensible anthropometric measurement definition (1:1 aligned with UE 5.9 BodyMeasurement).

    Supports all 5 MetaHuman BodyMeasurement::type_t kinds (plus legacy aliases):
      - "axis" / "height"           : signed vertical/axis span between 2 vertices (or full mesh bbox if empty)
      - "circumference"             : closed contour perimeter around ordered vertex_indices
      - "indexed_line" / "distance" : open polyline length across ordered vertex_indices
      - "sampled_line"              : open surface-sampled polyline length across ordered vertex_indices
      - "semantic"                  : linear functional `semantic_bias + semantic_weights @ raw_controls`
    """

    name: str
    kind: str  # "axis" | "height" | "circumference" | "indexed_line" | "sampled_line" | "distance" | "semantic"
    vertex_indices: List[int] = field(default_factory=list)
    # Exact plane-triangle barycentric edge samples: list of (v_a, v_b, alpha) -> p = alpha*V[v_a] + (1-alpha)*V[v_b]
    # Mirrors UE 5.9 BodyMeasurement barycentric surface sampling (zero-sawtooth smooth planar rings & surface curves!)
    edge_samples: List[Tuple[int, int, float]] = field(default_factory=list)
    axis: int = 1  # axis for "axis"/"height" (1=Y-up, 2=Z-up)
    # MetaHuman BodyMeasurement & solve_hierarchy extensions (all optional for full customizability)
    semantic_weights: Optional[List[float]] = None  # (N_raw,) linear weights for kind == "semantic"
    semantic_bias: float = 0.0
    solve_stage: int = 0  # 0 = global stage, 1..N = regional solve_hierarchy stages
    solve_regions: List[str] = field(default_factory=list)  # unlocked regions in this stage ([] -> ["global"])
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    alias: Optional[str] = None
    category: str = "Custom"
    triangle_samples: List[Tuple[List[int], List[float]]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "vertex_indices": [int(i) for i in self.vertex_indices],
            "triangle_samples": self.triangle_samples,
            "edge_samples": [[int(a), int(b), float(t)] for a, b, t in self.edge_samples],
            "axis": int(self.axis),
            "semantic_weights": [float(w) for w in self.semantic_weights] if self.semantic_weights is not None else None,
            "semantic_bias": float(self.semantic_bias),
            "solve_stage": int(self.solve_stage),
            "solve_regions": list(self.solve_regions),
            "min_value": float(self.min_value) if self.min_value is not None else None,
            "max_value": float(self.max_value) if self.max_value is not None else None,
            "alias": self.alias,
            "category": self.category,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MeasurementContourSpec":
        sw = data.get("semantic_weights")
        es = data.get("edge_samples") or []
        return cls(
            name=data["name"],
            kind=data["kind"],
            vertex_indices=[int(i) for i in data.get("vertex_indices", [])],
            triangle_samples=[(ids, w) for ids, w in data.get("triangle_samples", [])],
            edge_samples=[(int(s[0]), int(s[1]), float(s[2])) for s in es],
            axis=int(data.get("axis", 1)),
            semantic_weights=[float(w) for w in sw] if sw is not None else None,
            semantic_bias=float(data.get("semantic_bias", 0.0)),
            solve_stage=int(data.get("solve_stage", 0)),
            solve_regions=list(data.get("solve_regions", [])),
            min_value=float(data["min_value"]) if data.get("min_value") is not None else None,
            max_value=float(data["max_value"]) if data.get("max_value") is not None else None,
            alias=data.get("alias"),
            category=data.get("category", "Custom"),
        )


@dataclass
class SkeletonProportionSpec:
    """Explicit skeleton proportion control group (mirrors MetaHuman BodyAttribute::Skeleton).

    Scales specific bone chains along their bone axis (length) or lateral offset (width)
    independently of surface soft-tissue shape, then propagates smoothly to the mesh via skinning.
    """

    name: str
    joint_indices: List[int]  # bones whose local translation vectors are scaled
    scale_axes: List[int] = field(default_factory=lambda: [0, 1, 2])  # which local axes (0=X,1=Y,2=Z) to scale
    min_scale: float = 0.75
    max_scale: float = 1.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "joint_indices": [int(i) for i in self.joint_indices],
            "scale_axes": [int(a) for a in self.scale_axes],
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkeletonProportionSpec":
        return cls(
            name=data["name"],
            joint_indices=[int(i) for i in data["joint_indices"]],
            scale_axes=[int(a) for a in data.get("scale_axes", [0, 1, 2])],
            min_scale=float(data.get("min_scale", 0.75)),
            max_scale=float(data.get("max_scale", 1.25)),
        )


@dataclass
class ExpressionRegionSpec:
    """Regional grouping of facial expression controls, joints, and vertices for modular control."""

    name: str
    gui_control_names: List[str]
    joint_indices: List[int] = field(default_factory=list)
    vertex_indices: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "gui_control_names": list(self.gui_control_names),
            "joint_indices": [int(i) for i in self.joint_indices],
            "vertex_indices": [int(i) for i in self.vertex_indices],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpressionRegionSpec":
        return cls(
            name=data["name"],
            gui_control_names=list(data.get("gui_control_names", [])),
            joint_indices=[int(i) for i in data.get("joint_indices", [])],
            vertex_indices=[int(i) for i in data.get("vertex_indices", [])],
        )


@dataclass
class OrganSpec:
    """Declarative biological organ specification supporting arbitrary humanoid or creature anatomy.

    Eliminates bilateral/humanoid hardcoding: a creature can declare 1 central cyclops eyeball,
    1 asymmetric right ear, 3 eyes, horns, fangs, tentacles, or multiple jaws without changing core code.
    """

    name: str
    kind: str  # "eyeball" | "ear" | "jaw" | "horn" | "fang" | "tail" | "limb" | "tentacle" | "teeth" | "custom"
    joint_names: List[str] = field(default_factory=list)
    surrounding_joint_names: List[str] = field(default_factory=list)  # e.g. eyelid/socket bones for eyeballs
    rigid_body: bool = False  # True -> rigid socket seating (eyeballs, teeth, horns, fangs)
    pure_rotation: bool = False  # True -> max_trans = 0 in ReverseRigCompiler (eyeballs, hinge joints)
    max_rot_rad: float = 0.45
    front_axis: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    contact_clamped_controls: List[str] = field(default_factory=list)  # e.g. blink curves clamped <= 1.0x gain
    color_rgb: Optional[List[float]] = None  # optional base tint for viewport shading
    iris_rgb: Optional[List[float]] = None  # optional iris tint for eyeball shading

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "joint_names": list(self.joint_names),
            "surrounding_joint_names": list(self.surrounding_joint_names),
            "rigid_body": bool(self.rigid_body),
            "pure_rotation": bool(self.pure_rotation),
            "max_rot_rad": float(self.max_rot_rad),
            "front_axis": [float(x) for x in self.front_axis],
            "contact_clamped_controls": list(self.contact_clamped_controls),
            "color_rgb": [float(x) for x in self.color_rgb] if self.color_rgb is not None else None,
            "iris_rgb": [float(x) for x in self.iris_rgb] if self.iris_rgb is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OrganSpec":
        return cls(
            name=data["name"],
            kind=data.get("kind", "custom"),
            joint_names=list(data.get("joint_names", [])),
            surrounding_joint_names=list(data.get("surrounding_joint_names", [])),
            rigid_body=bool(data.get("rigid_body", False)),
            pure_rotation=bool(data.get("pure_rotation", False)),
            max_rot_rad=float(data.get("max_rot_rad", 0.45)),
            front_axis=[float(x) for x in data.get("front_axis", [0.0, 0.0, 1.0])],
            contact_clamped_controls=list(data.get("contact_clamped_controls", [])),
            color_rgb=[float(x) for x in data["color_rgb"]] if data.get("color_rgb") is not None else None,
            iris_rgb=[float(x) for x in data["iris_rgb"]] if data.get("iris_rgb") is not None else None,
        )


@dataclass
class JointPlan:
    """Structural translations keyed by their distal endpoints."""
    owners: Dict[str, str] = field(default_factory=dict)
    fixed: List[str] = field(default_factory=list)
    limits: Dict[str, int] = field(default_factory=dict)
    carriers: Dict[str, str] = field(default_factory=dict)
    followers: Dict[str, str] = field(default_factory=dict)
    correctives: List[str] = field(default_factory=list)
    mirrors: Dict[str, str] = field(default_factory=dict)


@dataclass
class ArchetypeSpec:
    """Complete topology-, skeleton-, and rig-agnostic archetype specification (v3.0 Dual-Track).

    Unified schema for both Humanoid (bilateral MetaHuman-aligned) and Non-Humanoid / Creature
    (asymmetric, arbitrary organ count: 1 eye, 1 ear, horns, tails, quadrupeds) rigs.
    """

    name: str
    domain: str  # "body" | "face" | "combined" | "creature"
    up_axis: str  # "Y" or "Z"
    vertices: np.ndarray  # (V, 3) float32 canonical rest mesh
    faces: np.ndarray  # (F, 3) int32 triangle indices
    uvs: Optional[np.ndarray] = None  # (V, 2) float32 optional
    skeleton: Optional[SkeletonSpec] = None
    default_skin_weights: Optional[np.ndarray] = None  # (V, J) float32 dense or sparse-initialized
    rig_schema: Optional[RigSchema] = None
    regions: List[PatchSpec] = field(default_factory=list)
    measurements: List[MeasurementContourSpec] = field(default_factory=list)
    skeleton_proportions: List[SkeletonProportionSpec] = field(default_factory=list)
    expression_regions: List[ExpressionRegionSpec] = field(default_factory=list)
    landmarks: Dict[str, int] = field(default_factory=dict)  # landmark_name -> vertex_idx
    symmetry_vertex_map: Optional[np.ndarray] = None  # (V,) int32 mirrored vertex index
    neck_seam_vertices: List[int] = field(default_factory=list)
    accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # name -> (V_acc, F_acc)
    # Dual-track Humanoid / Non-Humanoid metadata (v3.0, backward-compatible defaults)
    character_type: str = "humanoid"  # "humanoid" | "creature"
    symmetry_mode: str = "bilateral"  # "bilateral" | "asymmetric" | "radial"
    organs: List[OrganSpec] = field(default_factory=list)
    locked_expression_joints: List[str] = field(default_factory=list)  # structural roots locked during RigLogic compile
    base_region_names: List[str] = field(default_factory=lambda: ["cranium"])  # regions kept untapered in Patch PCA

    joint_plan: Optional[JointPlan] = None
    staged_solver: bool = False
    # A registered head shares these vertices with its full-body training set.
    body_vertex_indices: Optional[np.ndarray] = None
    attachment_weights: Optional[np.ndarray] = None
    # For size-normalized identity training. Pose skinning continues to use the source weights.
    scale_measurement: Optional[str] = None
    identity_weights: Optional[np.ndarray] = None

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": self.name,
            "domain": self.domain,
            "up_axis": self.up_axis,
            "joint_plan": vars(self.joint_plan) if self.joint_plan else None,
            "staged_solver": self.staged_solver,
            "scale_measurement": self.scale_measurement,
            "character_type": self.character_type,
            "symmetry_mode": self.symmetry_mode,
            "skeleton": self.skeleton.to_dict() if self.skeleton else None,
            "rig_schema": self.rig_schema.to_dict() if self.rig_schema else None,
            "regions": [r.to_dict() for r in self.regions],
            "measurements": [m.to_dict() for m in self.measurements],
            "skeleton_proportions": [sp.to_dict() for sp in self.skeleton_proportions],
            "expression_regions": [er.to_dict() for er in self.expression_regions],
            "organs": [o.to_dict() for o in self.organs],
            "locked_expression_joints": list(self.locked_expression_joints),
            "base_region_names": list(self.base_region_names),
            "landmarks": {k: int(v) for k, v in self.landmarks.items()},
            "neck_seam_vertices": [int(i) for i in self.neck_seam_vertices],
            "accessory_names": list(self.accessories.keys()),
        }
        (out_dir / "archetype_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        arrays: Dict[str, np.ndarray] = {
            "vertices": self.vertices.astype(np.float32),
            "faces": self.faces.astype(np.int32),
        }
        if self.uvs is not None:
            arrays["uvs"] = self.uvs.astype(np.float32)
        if self.default_skin_weights is not None:
            arrays["default_skin_weights"] = self.default_skin_weights.astype(np.float32)
        if self.identity_weights is not None:
            arrays["identity_weights"] = self.identity_weights.astype(np.float32)
        if self.symmetry_vertex_map is not None:
            arrays["symmetry_vertex_map"] = self.symmetry_vertex_map.astype(np.int32)
        if self.body_vertex_indices is not None:
            arrays["body_vertex_indices"] = self.body_vertex_indices.astype(np.int32)
            arrays["attachment_weights"] = self.attachment_weights.astype(np.float32)
        for acc_name, (acc_v, acc_f) in self.accessories.items():
            arrays[f"acc_{acc_name}_v"] = acc_v.astype(np.float32)
            arrays[f"acc_{acc_name}_f"] = acc_f.astype(np.int32)
        np.savez_compressed(out_dir / "archetype_geo.npz", **arrays)
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> "ArchetypeSpec":
        in_dir = Path(directory)
        meta = json.loads((in_dir / "archetype_meta.json").read_text(encoding="utf-8"))
        geo = np.load(in_dir / "archetype_geo.npz")
        accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for acc_name in meta.get("accessory_names", []):
            accessories[acc_name] = (
                geo[f"acc_{acc_name}_v"].astype(np.float32),
                geo[f"acc_{acc_name}_f"].astype(np.int32),
            )
        return cls(
            name=meta["name"],
            domain=meta["domain"],
            up_axis=meta.get("up_axis", "Y"),
            vertices=geo["vertices"].astype(np.float32),
            faces=geo["faces"].astype(np.int32),
            uvs=geo["uvs"].astype(np.float32) if "uvs" in geo else None,
            skeleton=SkeletonSpec.from_dict(meta["skeleton"]) if meta.get("skeleton") else None,
            default_skin_weights=geo["default_skin_weights"].astype(np.float32) if "default_skin_weights" in geo else None,
            identity_weights=geo["identity_weights"].astype(np.float32) if "identity_weights" in geo else None,
            scale_measurement=meta.get("scale_measurement"),
            rig_schema=RigSchema.from_dict(meta["rig_schema"]) if meta.get("rig_schema") else None,
            regions=[PatchSpec.from_dict(r) for r in meta.get("regions", [])],
            measurements=[MeasurementContourSpec.from_dict(m) for m in meta.get("measurements", [])],
            skeleton_proportions=[SkeletonProportionSpec.from_dict(sp) for sp in meta.get("skeleton_proportions", [])],
            expression_regions=[ExpressionRegionSpec.from_dict(er) for er in meta.get("expression_regions", [])],
            landmarks={k: int(v) for k, v in meta.get("landmarks", {}).items()},
            symmetry_vertex_map=geo["symmetry_vertex_map"].astype(np.int32) if "symmetry_vertex_map" in geo else None,
            body_vertex_indices=geo.get("body_vertex_indices"),
            attachment_weights=geo.get("attachment_weights"),
            neck_seam_vertices=[int(i) for i in meta.get("neck_seam_vertices", [])],
            accessories=accessories,
            joint_plan=JointPlan(**meta["joint_plan"]) if meta.get("joint_plan") else None,
            staged_solver=meta.get("staged_solver", meta["name"].startswith(("metacha", "meta_mhr"))),
            character_type=meta.get("character_type", "humanoid"),
            symmetry_mode=meta.get("symmetry_mode", "bilateral"),
            organs=[OrganSpec.from_dict(o) for o in meta.get("organs", [])],
            locked_expression_joints=list(meta.get("locked_expression_joints", [])),
            base_region_names=list(meta.get("base_region_names", ["cranium"])),
        )
