"""Bidirectional Global Semantic Controller (Semantics <-> PCA Latent Space).

Enables intuitive high-level semantic sliders (gender, age, height, weight, muscle,
proportions, ethnicity, or any private dataset attributes) on top of arbitrary PCA spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import json
import numpy as np


@dataclass
class SemanticRegressor:
    """Linear Ridge bidirectional mapping between named semantic attributes and latent vector."""

    semantic_names: List[str]
    semantic_min: np.ndarray  # (S,)
    semantic_max: np.ndarray  # (S,)
    semantic_mean: np.ndarray  # (S,)
    semantic_std: np.ndarray  # (S,)
    latent_mean: np.ndarray  # (D,)
    sem_to_latent: np.ndarray  # (D, S) maps normalized semantic delta -> latent delta
    latent_to_sem: np.ndarray  # (S, D) maps latent delta -> normalized semantic delta

    def predict_latent(self, semantic_values: Dict[str, float]) -> np.ndarray:
        """Map named semantic slider values to latent vector (D,)."""
        s = self.semantic_mean.copy()
        for i, name in enumerate(self.semantic_names):
            if name in semantic_values:
                s[i] = float(semantic_values[name])
        s_norm = (s - self.semantic_mean) / np.maximum(self.semantic_std, 1e-5)
        return (self.latent_mean + self.sem_to_latent @ s_norm).astype(np.float32)

    def predict_semantics(self, latent: np.ndarray) -> Dict[str, float]:
        """Read back estimated semantic attribute values from a latent vector (D,)."""
        z = np.asarray(latent, dtype=np.float32).reshape(-1)
        s_norm = self.latent_to_sem @ (z - self.latent_mean)
        s = self.semantic_mean + s_norm * self.semantic_std
        return {name: float(s[i]) for i, name in enumerate(self.semantic_names)}

    def default_semantics(self) -> Dict[str, float]:
        return {name: float(self.semantic_mean[i]) for i, name in enumerate(self.semantic_names)}

    @classmethod
    def fit(
        cls,
        semantic_samples: Dict[str, np.ndarray],  # attr_name -> (N,)
        latent_samples: np.ndarray,  # (N, D)
        ridge_lambda: float = 1e-2,
    ) -> "SemanticRegressor":
        names = sorted(semantic_samples.keys())
        S_mat = np.stack([np.asarray(semantic_samples[k], dtype=np.float32) for k in names], axis=1)  # (N, S)
        Z_mat = np.asarray(latent_samples, dtype=np.float32)  # (N, D)
        N, S = S_mat.shape
        D = Z_mat.shape[1]

        s_min = S_mat.min(axis=0).astype(np.float32)
        s_max = S_mat.max(axis=0).astype(np.float32)
        s_mean = S_mat.mean(axis=0).astype(np.float32)
        s_std = np.maximum(S_mat.std(axis=0), 1e-4).astype(np.float32)
        S_norm = (S_mat - s_mean[None, :]) / s_std[None, :]

        z_mean = Z_mat.mean(axis=0).astype(np.float32)
        Z_c = Z_mat - z_mean[None, :]

        # Ridge: S_norm @ W^T ≈ Z_c  =>  W = (Z_c^T S_norm)(S_norm^T S_norm + λI)^-1
        StS = S_norm.T @ S_norm + float(ridge_lambda) * N * np.eye(S, dtype=np.float32)
        sem_to_latent = np.linalg.solve(StS, S_norm.T @ Z_c).T.astype(np.float32)  # (D, S)

        ZtZ = Z_c.T @ Z_c + float(ridge_lambda) * N * np.eye(D, dtype=np.float32)
        latent_to_sem = np.linalg.solve(ZtZ, Z_c.T @ S_norm).T.astype(np.float32)  # (S, D)

        return cls(
            semantic_names=names,
            semantic_min=s_min,
            semantic_max=s_max,
            semantic_mean=s_mean,
            semantic_std=s_std,
            latent_mean=z_mean,
            sem_to_latent=sem_to_latent,
            latent_to_sem=latent_to_sem,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            names_json=np.array(json.dumps(self.semantic_names)),
            semantic_min=self.semantic_min,
            semantic_max=self.semantic_max,
            semantic_mean=self.semantic_mean,
            semantic_std=self.semantic_std,
            latent_mean=self.latent_mean,
            sem_to_latent=self.sem_to_latent,
            latent_to_sem=self.latent_to_sem,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SemanticRegressor":
        arr = np.load(path, allow_pickle=False)
        return cls(
            semantic_names=json.loads(str(arr["names_json"])),
            semantic_min=arr["semantic_min"].astype(np.float32),
            semantic_max=arr["semantic_max"].astype(np.float32),
            semantic_mean=arr["semantic_mean"].astype(np.float32),
            semantic_std=arr["semantic_std"].astype(np.float32),
            latent_mean=arr["latent_mean"].astype(np.float32),
            sem_to_latent=arr["sem_to_latent"].astype(np.float32),
            latent_to_sem=arr["latent_to_sem"].astype(np.float32),
        )
