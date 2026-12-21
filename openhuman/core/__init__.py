"""Core differentiable math, schema, deformation, rigging, and calibration primitives."""

from .specs import (
    ArchetypeSpec,
    ExpressionRegionSpec,
    MeasurementContourSpec,
    OrganSpec,
    PatchSpec,
    RBFSolverSpec,
    RigSchema,
    SkeletonProportionSpec,
    SkeletonSpec,
    TwistSwingSpec,
)
from .semantic_map import SemanticRegressor
from .validator import DatasetValidator, ValidationReport
from .skinning import (
    compute_bind_matrices,
    euler_xyz_to_matrix,
    fix_joint_orients,
    forward_kinematics,
    inverse_lbs,
    lbs,
    matrix_to_euler_xyz,
    matrix_to_quaternion,
    quaternion_to_matrix,
    RBFLogicLayer,
    TwistSwingLayer,
)
from .rig_logic import OpenRigLogic, RigLogicState
from .sparse_pca import SparseMatrixPCA
from .joint_estimator import JointEstimator
from .body_model import BodyModel, BodyState
from .patch_blend_model import PatchBlendModel, PatchBlendState
from .gene_code import GeneCodeCalibrator
from .volumetric_morph import VolumetricGridMorpher, adapt_neck_seam, deformation_transfer
from .teeth import TeethProperties, build_anatomical_teeth_for_head, deform_teeth_vertices

__all__ = [
    "ArchetypeSpec",
    "MeasurementContourSpec",
    "PatchSpec",
    "RBFSolverSpec",
    "RigSchema",
    "SkeletonSpec",
    "TwistSwingSpec",
    "compute_bind_matrices",
    "euler_xyz_to_matrix",
    "fix_joint_orients",
    "forward_kinematics",
    "inverse_lbs",
    "lbs",
    "matrix_to_euler_xyz",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
    "RBFLogicLayer",
    "TwistSwingLayer",
    "OpenRigLogic",
    "RigLogicState",
    "SparseMatrixPCA",
    "JointEstimator",
    "BodyModel",
    "BodyState",
    "PatchBlendModel",
    "PatchBlendState",
    "GeneCodeCalibrator",
    "VolumetricGridMorpher",
    "adapt_neck_seam",
    "deformation_transfer",
]
