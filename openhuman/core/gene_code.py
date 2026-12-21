"""GeneCode Calibrator (mirrors MetaHuman RigCalibrationCore::CalibrateExpressionsAndSkinning).

Unifies Neutral identity parameters, Expression rig parameters (joint deltas + blendshapes),
and Face skinning parameters into a per-region shared linear GeneCode subspace.

Given observed parameters for a new face (typically Neutral, optionally plus a few scanned expressions):
    x = (A^T A + λ I)^-1 A^T (b - μ_obs)
    all_params = μ + M^T x
instantly predicts ALL calibrated facial expressions and facial skinning weights for that identity!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np


@dataclass
class RegionGeneCode:
    """Joint PCA subspace for one facial region covering neutral, expressions, and skinning."""

    region_name: str
    mean: np.ndarray  # (D_total,)
    modes: np.ndarray  # (K_gene, D_total) rows are principal directions
    block_ranges: Dict[str, Tuple[int, int]]  # block_name ("neutral", expr_name, "skinning") -> [start, end)


class GeneCodeCalibrator:
    """Per-region Ridge regression calibrator for facial expressions and skinning."""

    def __init__(
        self,
        region_codes: Dict[str, RegionGeneCode],
        expression_names: List[str],
        neutral_name: str = "neutral",
        skinning_name: str = "skinning",
    ):
        self.region_codes = region_codes
        self.expression_names = list(expression_names)
        self.neutral_name = neutral_name
        self.skinning_name = skinning_name

    def calibrate(
        self,
        observed_params_by_region: Dict[str, Dict[str, np.ndarray]],
        regularization: float = 0.1,
        linearize_observed: bool = False,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Predict all unobserved expressions & skinning parameters per region.

        Args:
            observed_params_by_region: {region_name: {block_name: vec}} (must include at least neutral)
            regularization: Ridge penalty λ (mirrors RigCalibrationParams::regularization)
            linearize_observed: If True, also project observed blocks onto the GeneCode subspace
        Returns:
            calibrated: {region_name: {block_name: vec}} for neutral, all expressions, and skinning
        """
        out: Dict[str, Dict[str, np.ndarray]] = {}
        for region_name, rc in self.region_codes.items():
            obs = observed_params_by_region.get(region_name, {})
            if not obs:
                # Default to mean for unobserved regions
                out[region_name] = {
                    bname: rc.mean[s:e].copy() for bname, (s, e) in rc.block_ranges.items()
                }
                continue

            rows_A = []
            vec_b = []
            vec_mu = []
            for bname, pvec in obs.items():
                if bname not in rc.block_ranges:
                    continue
                s, e = rc.block_ranges[bname]
                if e <= s:
                    continue
                rows_A.append(rc.modes[:, s:e].T)  # (e-s, K_gene)
                vec_b.append(np.asarray(pvec, dtype=np.float32).reshape(-1))
                vec_mu.append(rc.mean[s:e])

            if not rows_A:
                out[region_name] = {
                    bname: rc.mean[s:e].copy() for bname, (s, e) in rc.block_ranges.items()
                }
                continue

            A = np.vstack(rows_A).astype(np.float64)  # (D_obs, K_gene)
            b = np.concatenate(vec_b).astype(np.float64)
            mu_obs = np.concatenate(vec_mu).astype(np.float64)

            K = A.shape[1]
            # Exact RigCalibrationCore.cpp L167 formula:
            # x = (A^T A + λ I)^-1 A^T (b - μ_obs)
            AtA = A.T @ A + float(regularization) * np.eye(K, dtype=np.float64)
            x = np.linalg.solve(AtA, A.T @ (b - mu_obs))
            # Clamp latent GeneCode score to ±4σ so extreme out-of-distribution sculpts remain physically bounded
            x = np.clip(x, -4.0, 4.0)
            all_weights = (rc.mean.astype(np.float64) + rc.modes.astype(np.float64).T @ x).astype(np.float32)

            reg_out: Dict[str, np.ndarray] = {}
            for bname, (s, e) in rc.block_ranges.items():
                if bname in obs and not linearize_observed:
                    reg_out[bname] = np.asarray(obs[bname], dtype=np.float32).copy()
                else:
                    reg_out[bname] = all_weights[s:e].copy()
            out[region_name] = reg_out
        return out

    @classmethod
    def fit(
        cls,
        region_block_samples: Dict[str, Dict[str, np.ndarray]],
        expression_names: List[str],
        max_gene_modes: int = 32,
        variance_ratio: float = 0.995,
        neutral_name: str = "neutral",
        skinning_name: str = "skinning",
    ) -> "GeneCodeCalibrator":
        """Train per-region GeneCode joint PCA from multi-identity block samples.

        Args:
            region_block_samples: {region_name: {block_name: (N, D_block)}}
        """
        region_codes: Dict[str, RegionGeneCode] = {}
        for rname, blocks in region_block_samples.items():
            ordered_names = [neutral_name] + [e for e in expression_names if e in blocks]
            if skinning_name in blocks:
                ordered_names.append(skinning_name)

            ranges: Dict[str, Tuple[int, int]] = {}
            mats = []
            offset = 0
            for bname in ordered_names:
                mat = np.asarray(blocks[bname], dtype=np.float32)
                D = mat.shape[1]
                ranges[bname] = (offset, offset + D)
                offset += D
                mats.append(mat)

            X = np.concatenate(mats, axis=1)  # (N, D_total)
            mean = X.mean(axis=0).astype(np.float32)
            centered = X - mean[None, :]
            U, S, Vt = np.linalg.svd(centered, full_matrices=False)
            energy = S ** 2
            tot = float(energy.sum())
            if tot <= 1e-12:
                modes = np.zeros((1, X.shape[1]), dtype=np.float32)
            else:
                cum = np.cumsum(energy) / tot
                k = int(np.searchsorted(cum, variance_ratio) + 1)
                k = max(1, min(k, max_gene_modes, Vt.shape[0]))
                # Scale principal directions by singular values / sqrt(N) so Ridge λ is scale-calibrated
                scale = (S[:k] / np.sqrt(max(X.shape[0] - 1, 1))).astype(np.float32)
                modes = (Vt[:k] * scale[:, None]).astype(np.float32)

            region_codes[rname] = RegionGeneCode(
                region_name=rname,
                mean=mean,
                modes=modes,
                block_ranges=ranges,
            )

        return cls(
            region_codes=region_codes,
            expression_names=expression_names,
            neutral_name=neutral_name,
            skinning_name=skinning_name,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "expression_names": self.expression_names,
            "neutral_name": self.neutral_name,
            "skinning_name": self.skinning_name,
            "regions": {
                rname: {
                    "block_ranges": {k: [int(v[0]), int(v[1])] for k, v in rc.block_ranges.items()}
                }
                for rname, rc in self.region_codes.items()
            },
        }
        arrays: Dict[str, np.ndarray] = {"meta_json": np.array(json.dumps(meta))}
        for i, (rname, rc) in enumerate(self.region_codes.items()):
            arrays[f"mean_{rname}"] = rc.mean.astype(np.float32)
            arrays[f"modes_{rname}"] = rc.modes.astype(np.float32)
        np.savez_compressed(out, **arrays)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "GeneCodeCalibrator":
        arr = np.load(path, allow_pickle=False)
        meta = json.loads(str(arr["meta_json"]))
        region_codes: Dict[str, RegionGeneCode] = {}
        for rname, rmeta in meta["regions"].items():
            region_codes[rname] = RegionGeneCode(
                region_name=rname,
                mean=arr[f"mean_{rname}"].astype(np.float32),
                modes=arr[f"modes_{rname}"].astype(np.float32),
                block_ranges={k: (int(v[0]), int(v[1])) for k, v in rmeta["block_ranges"].items()},
            )
        return cls(
            region_codes=region_codes,
            expression_names=meta["expression_names"],
            neutral_name=meta["neutral_name"],
            skinning_name=meta["skinning_name"],
        )
