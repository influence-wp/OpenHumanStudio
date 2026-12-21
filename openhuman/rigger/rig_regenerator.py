"""One-Click Rig Regenerator: rebuilds complete animatable Body & Face OpenRigLogic for any edited/conformed character."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np

from ..core.body_model import BodyModel, BodyState
from ..core.patch_blend_model import PatchBlendState
from ..core.rig_logic import OpenRigLogic
from ..trainer.train_face import TrainedFacePackage


@dataclass
class RegeneratedCharacter:
    """Self-contained regenerated character rigs & accessories ready for animation or export."""

    name: str
    body_rig: Optional[OpenRigLogic] = None
    face_rig: Optional[OpenRigLogic] = None
    face_accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    body_measurements: Dict[str, float] = field(default_factory=dict)


class RigRegenerator:
    """Regenerates BindPose, Skinning, Body RBF, GeneCode Face RigLogic, and Accessory Warps."""

    @staticmethod
    def regenerate(
        name: str,
        body_model: Optional[BodyModel] = None,
        body_state: Optional[BodyState] = None,
        face_package: Optional[TrainedFacePackage] = None,
        face_state: Optional[PatchBlendState] = None,
        gene_regularization: float = 0.1,
        use_deformation_transfer: bool = True,
    ) -> RegeneratedCharacter:
        body_rig: Optional[OpenRigLogic] = None
        measurements: Dict[str, float] = {}
        if body_model is not None and body_state is not None:
            ev = body_model.evaluate_state(body_state, evaluate_pose=False)
            measurements = ev["measurements"]
            body_rig = body_model.build_character_rig(body_state)

        face_rig: Optional[OpenRigLogic] = None
        accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if face_package is not None and face_state is not None:
            face_rig, accessories = face_package.regenerate_face_rig(
                face_state,
                regularization=gene_regularization,
                apply_deformation_transfer_for_deltas=use_deformation_transfer,
            )

        return RegeneratedCharacter(
            name=name,
            body_rig=body_rig,
            face_rig=face_rig,
            face_accessories=accessories,
            body_measurements=measurements,
        )
