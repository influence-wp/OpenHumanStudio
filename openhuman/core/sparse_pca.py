"""Regional SparseMatrixPCA (mirrors MetaHuman skin_model.binary & rbf_model.binary).

Exact formula from MetaHuman BodyShapeEditor.cpp (SparseMatrixPCA::calculateResult):
    pca_coeff_all = global_to_mods @ global_controls
    for each region r:
        region_delta = mods[r] @ pca_coeff_r
        scatter-add region_delta onto sparse support (rows_per_part[r], col_indices_per_row[row])
    result = mean + scatter_delta
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch


@dataclass
class SparseMatrixPCA:
    """Regional PCA model over a fixed sparse matrix support, driven by global shape controls."""

    shape: Tuple[int, int]  # (num_rows, num_cols)
    mean: np.ndarray  # (num_rows, num_cols) float32 (stored sparse on disk)
    mods: List[np.ndarray]  # per-part (num_part_entries, num_modes_r)
    rows_per_part: List[List[int]]
    col_indices_per_row: List[List[int]]
    global_to_mods: np.ndarray  # (total_modes, num_global_controls)

    @property
    def total_modes(self) -> int:
        return sum(m.shape[1] for m in self.mods)

    def predict(
        self,
        global_controls: np.ndarray,
        normalize_rows: bool = False,
        clamp_nonneg: bool = False,
        mode_deltas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict dense matrix (num_rows, num_cols) from global controls + optional explicit PCA mode deltas."""
        g = np.asarray(global_controls, dtype=np.float32).reshape(-1)
        result = self.mean.copy()
        if self.total_modes == 0:
            return self._postprocess(result, normalize_rows, clamp_nonneg)

        if g.size > 0 and self.global_to_mods.shape[1] == g.size:
            pca_all = self.global_to_mods @ g
        else:
            pca_all = np.zeros(self.total_modes, dtype=np.float32)

        if mode_deltas is not None and len(mode_deltas) > 0:
            md = np.asarray(mode_deltas, dtype=np.float32).reshape(-1)
            n = min(len(md), len(pca_all))
            pca_all = pca_all.copy()
            pca_all[:n] += md[:n]

        offset = 0
        for ri, mod in enumerate(self.mods):
            k = mod.shape[1]
            if k == 0:
                continue
            coeff = pca_all[offset : offset + k]
            offset += k
            region_delta = mod @ coeff  # (num_part_entries,)
            j_off = 0
            for row_idx in self.rows_per_part[ri]:
                cols = self.col_indices_per_row[row_idx]
                n_c = len(cols)
                if n_c > 0:
                    result[row_idx, cols] += region_delta[j_off : j_off + n_c]
                    j_off += n_c

        return self._postprocess(result, normalize_rows, clamp_nonneg)

    def predict_torch(
        self,
        global_controls: torch.Tensor,
        normalize_rows: bool = False,
        clamp_nonneg: bool = False,
    ) -> torch.Tensor:
        """Differentiable PyTorch prediction from global controls (num_global,)."""
        dev = global_controls.device
        dtype = global_controls.dtype
        result = torch.tensor(self.mean, dtype=dtype, device=dev)
        if self.total_modes == 0 or global_controls.numel() == 0:
            return self._postprocess_torch(result, normalize_rows, clamp_nonneg)

        g2m = torch.tensor(self.global_to_mods, dtype=dtype, device=dev)
        pca_all = g2m @ global_controls
        offset = 0
        for ri, mod_np in enumerate(self.mods):
            k = mod_np.shape[1]
            if k == 0:
                continue
            mod = torch.tensor(mod_np, dtype=dtype, device=dev)
            coeff = pca_all[offset : offset + k]
            offset += k
            region_delta = mod @ coeff
            r_indices = []
            c_indices = []
            for row_idx in self.rows_per_part[ri]:
                for col_idx in self.col_indices_per_row[row_idx]:
                    r_indices.append(row_idx)
                    c_indices.append(col_idx)
            if r_indices:
                delta_mat = torch.zeros_like(result)
                delta_mat[r_indices, c_indices] = region_delta
                result = result + delta_mat

        return self._postprocess_torch(result, normalize_rows, clamp_nonneg)

    @staticmethod
    def _postprocess(mat: np.ndarray, normalize_rows: bool, clamp_nonneg: bool) -> np.ndarray:
        if clamp_nonneg:
            mat = np.clip(mat, 0.0, None)
        if normalize_rows:
            s = mat.sum(axis=1, keepdims=True)
            mat = np.where(s > 1e-8, mat / np.maximum(s, 1e-8), mat)
        return mat

    @staticmethod
    def _postprocess_torch(mat: torch.Tensor, normalize_rows: bool, clamp_nonneg: bool) -> torch.Tensor:
        if clamp_nonneg:
            mat = torch.clamp(mat, min=0.0)
        if normalize_rows:
            s = mat.sum(dim=1, keepdim=True)
            mat = torch.where(s > 1e-8, mat / torch.clamp(s, min=1e-8), mat)
        return mat

    @classmethod
    def fit(
        cls,
        samples: np.ndarray,  # (N, R, C) float32
        global_controls: np.ndarray,  # (N, G) float32
        rows_per_part: Optional[List[List[int]]] = None,
        support_threshold: float = 1e-5,
        max_modes_per_part: int = 16,
        variance_ratio: float = 0.995,
        ridge_lambda: float = 1e-3,
    ) -> "SparseMatrixPCA":
        """Fit a MetaHuman-style regional SparseMatrixPCA from sample matrices & global shape controls."""
        N, R, C = samples.shape
        G = global_controls.shape[1]
        mean = samples.mean(axis=0).astype(np.float32)
        centered = (samples - mean[None, :, :]).astype(np.float32)

        # Determine active sparse support per row across all samples
        max_abs = np.max(np.abs(samples), axis=0)  # (R, C)
        col_indices_per_row: List[List[int]] = [
            np.where(max_abs[r] > support_threshold)[0].astype(int).tolist() for r in range(R)
        ]

        if rows_per_part is None:
            rows_per_part = [list(range(R))]

        mods: List[np.ndarray] = []
        all_coeffs_list: List[np.ndarray] = []

        for part_rows in rows_per_part:
            # Extract flattened active entries for this part across all N samples
            entry_cols = []
            for r in part_rows:
                cols = col_indices_per_row[r]
                if cols:
                    entry_cols.append(centered[:, r, :][:, cols])  # (N, len(cols))
            if not entry_cols:
                mods.append(np.zeros((0, 0), dtype=np.float32))
                continue

            X = np.concatenate(entry_cols, axis=1)  # (N, E_r)
            if np.allclose(X, 0.0, atol=1e-7):
                mods.append(np.zeros((X.shape[1], 0), dtype=np.float32))
                continue

            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            energy = S ** 2
            total_energy = float(energy.sum())
            if total_energy <= 1e-12:
                mods.append(np.zeros((X.shape[1], 0), dtype=np.float32))
                continue

            cum = np.cumsum(energy) / total_energy
            k = int(np.searchsorted(cum, variance_ratio) + 1)
            k = max(1, min(k, max_modes_per_part, Vt.shape[0]))
            basis = Vt[:k].T.astype(np.float32)  # (E_r, k)
            coeffs = (X @ basis).astype(np.float32)  # (N, k)
            mods.append(basis)
            all_coeffs_list.append(coeffs)

        if all_coeffs_list and G > 0:
            Y = np.concatenate(all_coeffs_list, axis=1)  # (N, total_modes)
            g_mean = global_controls.mean(axis=0, keepdims=True).astype(np.float32)
            g_centered = (global_controls - g_mean).astype(np.float32)
            # Ridge regression on centered controls; absorb intercept into `mean` so runtime stays exact!
            GtG = g_centered.T @ g_centered + ridge_lambda * np.eye(G, dtype=np.float32)
            global_to_mods = np.linalg.solve(GtG, g_centered.T @ Y).T.astype(np.float32)  # (total_modes, G)
            intercept_coeffs = -(global_to_mods @ g_mean.reshape(-1))
            offset = 0
            for ri, mod in enumerate(mods):
                k = mod.shape[1]
                if k == 0:
                    continue
                delta_part = mod @ intercept_coeffs[offset : offset + k]
                offset += k
                j_off = 0
                for row_idx in rows_per_part[ri]:
                    cols = col_indices_per_row[row_idx]
                    n_c = len(cols)
                    if n_c > 0:
                        mean[row_idx, cols] += delta_part[j_off : j_off + n_c]
                        j_off += n_c
        else:
            total_m = sum(m.shape[1] for m in mods)
            global_to_mods = np.zeros((total_m, G), dtype=np.float32)

        return cls(
            shape=(R, C),
            mean=mean,
            mods=mods,
            rows_per_part=rows_per_part,
            col_indices_per_row=col_indices_per_row,
            global_to_mods=global_to_mods,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Store mean sparsely + mods + metadata
        nz_r, nz_c = np.nonzero(np.abs(self.mean) > 1e-8)
        nz_v = self.mean[nz_r, nz_c].astype(np.float32)
        meta = {
            "version": "openhuman-0.0.2",
            "shape": list(self.shape),
            "num_parts": len(self.mods),
            "rows_per_part": self.rows_per_part,
            "col_indices_per_row": self.col_indices_per_row,
        }
        arrays: Dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps(meta)),
            "mean_r": nz_r.astype(np.int32),
            "mean_c": nz_c.astype(np.int32),
            "mean_v": nz_v,
            "global_to_mods": self.global_to_mods.astype(np.float32),
        }
        for i, m in enumerate(self.mods):
            arrays[f"mod_{i}"] = m.astype(np.float32)
        np.savez_compressed(out, **arrays)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SparseMatrixPCA":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        R, C = int(meta["shape"][0]), int(meta["shape"][1])
        mean = np.zeros((R, C), dtype=np.float32)
        mean[data["mean_r"], data["mean_c"]] = data["mean_v"]
        mods = [data[f"mod_{i}"].astype(np.float32) for i in range(int(meta["num_parts"]))]
        return cls(
            shape=(R, C),
            mean=mean,
            mods=mods,
            rows_per_part=meta["rows_per_part"],
            col_indices_per_row=meta["col_indices_per_row"],
            global_to_mods=data["global_to_mods"].astype(np.float32),
        )
