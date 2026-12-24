"""Dataset interfaces, custom folder loader, synthetic benchmark, and open-source adapters."""

from .base import BodyDataset, BodySample, FaceDataset, FaceSample, CustomFolderLoader
from .synthetic import generate_synthetic_body_dataset, generate_synthetic_face_dataset
from .ict_facekit import ICTFaceKitAdapter
from .anny_body import AnnyBodyAdapter
from .anny_face import AnnyFaceAdapter
from .mhr_body import MetachaBodyAdapter, MHRBodyAdapter

__all__ = [
    "BodyDataset",
    "BodySample",
    "FaceDataset",
    "FaceSample",
    "CustomFolderLoader",
    "generate_synthetic_body_dataset",
    "generate_synthetic_face_dataset",
    "ICTFaceKitAdapter",
    "AnnyBodyAdapter",
    "AnnyFaceAdapter",
    "MetachaBodyAdapter",
    "MHRBodyAdapter",
]
