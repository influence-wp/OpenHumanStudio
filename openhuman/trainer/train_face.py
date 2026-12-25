"""Industrial Face Training Pipeline v2 (16-Patch PatchBlendModel + Reverse RigLogic Compiler + Adaptive Face Skinning PCA + Semantics + GeneCode).

Trains from any custom FaceDataset (MODEL_SPEC_V2):
1. PatchBlendModel: jointly packs [FaceJoints, FaceVertices] across 14~18 overlapping facial patches,
   learns high-dimensional regional PCA bases with Gizmo local similarity controls & L/R symmetry.
2. Global Face SemanticRegressor: maps semantic attributes (gender, age, weight, ethnicity, etc.) <-> Patch PCA.
3. Warm-Started Reverse RigLogic Compiler: decomposes all 1-way (e.g. 52 ARKit/FACS) + 2-way/3-way PSD
   combo expressions into gauge-consistent 64-bone JointMatrix + Inverse-LBS residual BlendshapeMatrix.
4. Adaptive Face Skinning SparseMatrixPCA: models per-patch facial skinning variation across face shapes
   and exposes explicit facial skinning modal controls.
5. Per-Region GeneCode Calibrator: unifies [Neutral_PCA, Expr_Joints, Expr_BS] per patch so ANY sculpted or
   conformed face instantly regenerates a complete, calibrated, curve-drivable OpenRigLogic!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch

from ..core.gene_code import GeneCodeCalibrator
from ..core.patch_blend_model import PatchBlendModel, PatchBlendState, PatchRegionModel
from ..core.rig_logic import OpenRigLogic
from ..core.semantic_map import SemanticRegressor
from ..core.skinning import forward_kinematics
from ..core.sparse_pca import SparseMatrixPCA
from ..core.specs import SkeletonSpec
from ..core.validator import DatasetValidator
from ..core.volumetric_morph import VolumetricGridMorpher, deformation_transfer
from ..datasets.base import FaceDataset
from .compile_face_rig import CompileRigConfig, ReverseRigCompiler
from .mode_selection import energy_rank, visible_axes


@dataclass
class FaceTrainConfig:
    max_patch_modes: int = 10
    max_gene_modes: int = 24
    variance_ratio: float = 0.995
    compile_base_joint_steps: int = 60
    compile_per_id_joint_steps: int = 15  # warm-started from base rig!
    max_identities_for_full_compile: int = 24
    train_face_skin_pca: bool = True
    gene_regularization: float = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    min_relative_sigma: float = 0.


@dataclass
class FaceTrainMetrics:
    num_identities: int
    num_patches: int
    num_semantic_controls: int
    patch_mode_counts: Dict[str, int]
    total_patch_dimensions: int
    neutral_recon_rmse_mm: float
    mean_expression_compile_rmse_mm: float
    num_calibrated_expressions: int
    face_skin_pca_modes: int


class TrainedFacePackage:
    """Industrial Face Package v2: sculpting, semantics, conforming, skinning modes, and GeneCode Rig regeneration."""

    def __init__(
        self,
        patch_model: PatchBlendModel,
        gene_code: GeneCodeCalibrator,
        base_rig: OpenRigLogic,
        expression_names: List[str],
        region_joint_indices: Dict[str, List[int]],
        region_vertex_indices: Dict[str, List[int]],
        face_skin_pca: Optional[SparseMatrixPCA] = None,
        semantic_map: Optional[SemanticRegressor] = None,
        facial_transfer=None,
    ):
        self.patch_model = patch_model
        self.gene_code = gene_code
        self.base_rig = base_rig
        self.expression_names = list(expression_names)
        self.region_joint_indices = region_joint_indices
        self.region_vertex_indices = region_vertex_indices
        self.face_skin_pca = face_skin_pca
        self.semantic_map = semantic_map
        self.facial_transfer = facial_transfer

    def apply_semantics_to_state(self, state: PatchBlendState, semantic_values: Dict[str, float]) -> None:
        """Drive all facial patches simultaneously from high-level semantic attributes."""
        if self.semantic_map is None:
            return
        flat_pca = self.semantic_map.predict_latent(semantic_values)
        offset = 0
        for i, patch in enumerate(self.patch_model.patches):
            k = patch.pca_modes.shape[1]
            state.pca_weights[i] = flat_pca[offset : offset + k].copy()
            offset += k

    def predict_face_skin_weights(
        self,
        state: PatchBlendState,
        skin_mode_deltas: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict adaptive facial skinning weights (V, J) from face state + optional skinning mode deltas."""
        if self.face_skin_pca is not None:
            flat_pca = state.concatenate_pca_weights()
            return self.face_skin_pca.predict(
                flat_pca,
                normalize_rows=True,
                clamp_nonneg=True,
                mode_deltas=skin_mode_deltas,
            )
        return self.base_rig.skin_weights.detach().cpu().numpy().copy()

    def regenerate_face_rig(
        self,
        state: PatchBlendState,
        regularization: float = 0.1,
        apply_deformation_transfer_for_deltas: bool = True,
        skin_mode_deltas: Optional[np.ndarray] = None,
        region_expression_gains: Optional[Dict[str, float]] = None,
    ) -> Tuple[OpenRigLogic, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """Regenerate a fully calibrated facial OpenRigLogic (64 bones + adaptive skinning + 52+PSD expressions + accessories)."""
        state_param_only = state.clone()
        state_param_only.vertex_deltas = None
        param_joints, param_verts = self.patch_model.evaluate_state(state_param_only)
        final_joints, final_verts = self.patch_model.evaluate_state(state)

        arch = self.patch_model.archetype
        skel = arch.skeleton
        J = skel.num_joints
        V = arch.num_vertices
        schema = self.base_rig.schema
        dof = schema.dof_per_joint
        C = schema.num_total_controls

        # 1) GeneCode Ridge calibration across all facial patches
        observed: Dict[str, Dict[str, np.ndarray]] = {
            patch.name: {"neutral": state.pca_weights[i].astype(np.float32)}
            for i, patch in enumerate(self.patch_model.patches)
        }
        calibrated = self.gene_code.calibrate(observed, regularization=regularization)

        # 2) Reassemble calibrated JointMatrix & BlendshapeMatrix across patches
        new_jm = self.base_rig.joint_matrix.detach().cpu().numpy().copy()
        new_bm = self.base_rig.blendshape_matrix.detach().cpu().numpy().copy()
        name_to_col = {n: idx for idx, n in enumerate(schema.raw_control_names)}
        n_raw = schema.num_raw_controls
        for rule in schema.psd_rules:
            name_to_col[rule.name] = n_raw + rule.psd_index

        jm_accum = np.zeros_like(new_jm)
        jm_wsum = np.zeros((J * dof, C), dtype=np.float32)
        bm_accum = np.zeros_like(new_bm)
        bm_wsum = np.zeros((V * 3, C), dtype=np.float32)

        for patch in self.patch_model.patches:
            rname = patch.name
            if rname not in calibrated:
                continue
            r_joints = self.region_joint_indices.get(rname, [])
            r_verts = self.region_vertex_indices.get(rname, [])
            j_len = len(r_joints) * dof
            v_len = len(r_verts) * 3
            gain = float(region_expression_gains.get(rname, 1.0)) if region_expression_gains else 1.0

            for ename in self.expression_names:
                if ename not in calibrated[rname] or ename not in name_to_col:
                    continue
                col = name_to_col[ename]
                vec = calibrated[rname][ename] * gain
                if j_len > 0:
                    jd_block = vec[:j_len].reshape(len(r_joints), dof)
                    for idx_local, j_idx in enumerate(r_joints):
                        jm_accum[j_idx * dof : (j_idx + 1) * dof, col] += jd_block[idx_local]
                        jm_wsum[j_idx * dof : (j_idx + 1) * dof, col] += 1.0
                if v_len > 0 and len(vec) >= j_len + v_len:
                    bs_block = vec[j_len : j_len + v_len].reshape(len(r_verts), 3)
                    for idx_local, v_idx in enumerate(r_verts):
                        bm_accum[v_idx * 3 : (v_idx + 1) * 3, col] += bs_block[idx_local]
                        bm_wsum[v_idx * 3 : (v_idx + 1) * 3, col] += 1.0

        new_jm = np.where(jm_wsum > 1e-6, jm_accum / np.maximum(jm_wsum, 1e-6), new_jm)
        new_bm = np.where(bm_wsum > 1e-6, bm_accum / np.maximum(bm_wsum, 1e-6), new_bm)

        # Apply regional expression gains to expression_regions (e.g. brows_eyes, mouth_lips, jaw, tongue)
        if region_expression_gains and arch.expression_regions:
            gui_to_raw_idx: Dict[str, List[int]] = {}
            for rule in schema.gui_to_raw_rules:
                gname = schema.gui_control_names[rule.gui_index]
                gui_to_raw_idx.setdefault(gname, []).append(rule.raw_index)
            # Physical contact closures (e.g. eyelid blink) must never be amplified above 1.0x or lid penetrates cheek
            contact_clamped = {"CTRL_eyeBlinkLeft", "CTRL_eyeBlinkRight", "eyeBlinkLeft", "eyeBlinkRight"}
            for org in arch.organs:
                contact_clamped.update(org.contact_clamped_controls)
            raw_gain = np.ones(n_raw, dtype=np.float32)
            for er in arch.expression_regions:
                if er.name in region_expression_gains:
                    g_val = float(region_expression_gains[er.name])
                    for gname in er.gui_control_names:
                        g_eff = min(g_val, 1.0) if gname in contact_clamped else g_val
                        for r_idx in gui_to_raw_idx.get(gname, []):
                            new_jm[:, r_idx] *= g_eff
                            new_bm[:, r_idx] *= g_eff
                            raw_gain[r_idx] *= g_eff
            # Scale dependent PSD columns consistently with their constituent raw controls
            for rule in schema.psd_rules:
                psd_g = 1.0
                for c_idx in rule.input_control_indices:
                    if c_idx < n_raw:
                        psd_g *= float(raw_gain[c_idx])
                if abs(psd_g - 1.0) > 1e-6:
                    col = n_raw + rule.psd_index
                    new_jm[:, col] *= psd_g
                    new_bm[:, col] *= psd_g

        mean_scale = float(np.mean(state.scales)) if state.scales else 1.0
        if abs(mean_scale - 1.0) > 1e-4:
            for j in range(J):
                new_jm[j * dof : j * dof + 3, :] *= mean_scale

        # 3) Update skeleton bind pose local translations from final_joints
        local_t = np.array(
            [final_joints[j] if p < 0 else (final_joints[j] - final_joints[p]) for j, p in enumerate(skel.parent_indices)],
            dtype=np.float32,
        )
        new_skel = SkeletonSpec(
            joint_names=list(skel.joint_names),
            parent_indices=list(skel.parent_indices),
            rest_local_translations=local_t,
            rest_local_rotations_xyz=skel.rest_local_rotations_xyz.copy(),
            core_joint_indices=list(skel.core_joint_indices),
            surface_joint_vertex_map=dict(skel.surface_joint_vertex_map),
            dependent_joint_indices=list(skel.dependent_joint_indices),
        )

        # 4) Predict adaptive facial skinning weights
        new_skin_w = self.predict_face_skin_weights(state, skin_mode_deltas=skin_mode_deltas)

        # 5) Optional Deformation Transfer for out-of-distribution sculpted vertex deltas
        if (
            apply_deformation_transfer_for_deltas
            and state.vertex_deltas is not None
            and state.vertex_delta_scale != 0.0
            and float(np.linalg.norm(state.vertex_deltas)) > 1e-4
        ):
            for col in range(C):
                col_bs = new_bm[:, col].reshape(V, 3)
                if float(np.linalg.norm(col_bs)) > 1e-4:
                    transferred = deformation_transfer(
                        param_verts, param_verts + col_bs, final_verts, arch.faces, anchor_weight=0.05
                    )
                    new_bm[:, col] = (transferred - final_verts).reshape(-1)

        new_rig = OpenRigLogic(
            neutral_vertices=final_verts,
            faces=arch.faces,
            skeleton=new_skel,
            skin_weights=new_skin_w,
            schema=schema,
            joint_matrix=new_jm,
            blendshape_matrix=new_bm,
        )

        # 6) Volumetric 3D Grid Warp for rigid/deformable accessories
        warped_accessories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if arch.accessories:
            morpher = VolumetricGridMorpher(arch.vertices, final_verts)
            rigid_tokens = ("eye", "teeth", "horn", "fang", "tusk", "claw")
            for acc_name, (acc_v, acc_f) in arch.accessories.items():
                if any(tok in acc_name.lower() for tok in rigid_tokens):
                    warped_v = morpher.morph_rigid_part(acc_v)
                else:
                    warped_v = morpher.morph_points(acc_v)
                warped_accessories[acc_name] = (warped_v, acc_f.copy())

        return new_rig, warped_accessories

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.patch_model.save(out / "patch_model")
        self.gene_code.save(out / "gene_code.npz")
        self.base_rig.save(out / "base_rig")
        if self.face_skin_pca is not None:
            self.face_skin_pca.save(out / "face_skin_model.npz")
        if self.semantic_map is not None:
            self.semantic_map.save(out / "face_semantic_map.npz")
        if self.facial_transfer is not None:
            self.facial_transfer.save(out / "facial_transfer.npz")
        meta = {
            "has_facial_transfer": self.facial_transfer is not None,
            "schema_version": "2.0",
            "expression_names": self.expression_names,
            "region_joint_indices": self.region_joint_indices,
            "region_vertex_indices": self.region_vertex_indices,
            "has_face_skin_pca": self.face_skin_pca is not None,
            "has_semantic_map": self.semantic_map is not None,
        }
        (out / "face_package_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> "TrainedFacePackage":
        in_dir = Path(directory)
        meta = json.loads((in_dir / "face_package_meta.json").read_text(encoding="utf-8"))
        skin_pca = SparseMatrixPCA.load(in_dir / "face_skin_model.npz") if meta.get("has_face_skin_pca") else None
        sem_map = SemanticRegressor.load(in_dir / "face_semantic_map.npz") if meta.get("has_semantic_map") else None
        transfer = None
        if meta.get("has_facial_transfer"):
            from ..anim_driver.facial_transfer import FacialTransfer
            transfer = FacialTransfer.load(in_dir / "facial_transfer.npz")
        return cls(
            patch_model=PatchBlendModel.load(in_dir / "patch_model"),
            facial_transfer=transfer,
            gene_code=GeneCodeCalibrator.load(in_dir / "gene_code.npz"),
            base_rig=OpenRigLogic.load(in_dir / "base_rig"),
            expression_names=meta["expression_names"],
            region_joint_indices=meta["region_joint_indices"],
            region_vertex_indices=meta["region_vertex_indices"],
            face_skin_pca=skin_pca,
            semantic_map=sem_map,
        )


class FaceTrainer:
    """Industrial FaceTrainer v2: PatchBlendModel + Warm-Started Reverse RigLogic + Adaptive Face Skinning PCA + GeneCode."""

    def __init__(self, config: Optional[FaceTrainConfig] = None):
        self.cfg = config or FaceTrainConfig()

    def train(self, dataset: FaceDataset, *, calibration=None) -> Tuple[TrainedFacePackage, FaceTrainMetrics]:
        if dataset.archetype.body_vertex_indices is not None or calibration is not None:
            from ..calibration.workflow import require_review
            require_review(dataset, calibration)
        DatasetValidator.validate_face_dataset(dataset).raise_if_invalid()
        arch = dataset.archetype
        assert arch.skeleton is not None and arch.rig_schema is not None
        skel = arch.skeleton
        schema = arch.rig_schema
        N = dataset.num_samples
        V = arch.num_vertices
        J = skel.num_joints
        dof = schema.dof_per_joint

        verts_all = dataset.neutral_vertices_array()  # (N, V, 3)
        arch_bind = forward_kinematics(
            torch.tensor(skel.rest_local_translations),
            torch.tensor(skel.rest_local_rotations_xyz),
            skel.parent_indices,
        ).numpy()
        arch_wj = arch_bind[:, :3, 3]
        joints_all = np.zeros((N, J, 3), dtype=np.float32)
        for i, s in enumerate(dataset.samples):
            if s.world_joints is not None:
                joints_all[i] = s.world_joints
            else:
                for j in range(J):
                    nn = int(np.argmin(np.linalg.norm(arch.vertices - arch_wj[j], axis=1)))
                    joints_all[i, j] = arch_wj[j] + (verts_all[i, nn] - arch.vertices[nn])

        packed_all = np.concatenate([joints_all, verts_all], axis=1)  # (N, J+V, 3)
        base_packed = packed_all.mean(axis=0).astype(np.float32)

        # ------------------------------------------------------------------
        # Stage 1: Multi-Patch PatchBlendModel (Joints + Vertices)
        # ------------------------------------------------------------------
        patches: List[PatchRegionModel] = []
        neutral_pca_coeffs: Dict[str, np.ndarray] = {}
        patch_translations = {}
        region_joint_indices: Dict[str, List[int]] = {}
        region_vertex_indices: Dict[str, List[int]] = {}

        regions = arch.regions if arch.regions else [
            type("Tmp", (), {"name": "global", "vertex_indices": np.arange(V, dtype=np.int32),
                             "weights": np.ones(V, dtype=np.float32), "symmetric_partner": None, "gizmo_vertex_index": 0})()
        ]

        # Surface anchors are already represented by their vertices. Counting
        # them again would change the PCA metric when a support is added.
        base_sw_ref = arch.identity_weights if arch.identity_weights is not None else arch.default_skin_weights
        structural = np.asarray([j for j in range(J) if j not in skel.surface_joint_vertex_map], dtype=np.int32)
        # Pass 1A: build packed indices & blend weights for all patches first so we know exact normalized ownership
        patch_meta_tmp = []
        w_sum_packed = np.zeros(J + V, dtype=np.float32)
        for region in regions:
            v_idx = region.vertex_indices.astype(np.int32)
            v_w = region.weights.astype(np.float32)
            patch_center = base_packed[J + v_idx].mean(axis=0)
            patch_radius = float(np.max(np.linalg.norm(base_packed[J + v_idx] - patch_center, axis=1))) + 1e-5
            v_w_full = np.zeros(V, dtype=np.float32)
            v_w_full[v_idx] = v_w
            j_w_all = np.zeros(J, dtype=np.float32)
            for j in structural:
                if base_sw_ref is not None and float(base_sw_ref[:, j].sum()) > 1e-4:
                    j_w_all[j] = float((base_sw_ref[:, j] @ v_w_full) / (float(base_sw_ref[:, j].sum()) + 1e-8))
                else:
                    nn_v = int(np.argmin(np.linalg.norm(base_packed[J:] - base_packed[j], axis=1)))
                    j_w_all[j] = float(v_w_full[nn_v])
            j_idx = np.where(j_w_all > 0.04)[0].astype(np.int32)
            if len(j_idx) == 0:
                j_dists = np.linalg.norm(base_packed[:J] - patch_center, axis=1)
                j_idx = structural[j_dists[structural] <= patch_radius]
                j_w = np.exp(-((j_dists[j_idx] / max(patch_radius * 0.5, 1e-4)) ** 2)).astype(np.float32)
            else:
                j_w = j_w_all[j_idx].astype(np.float32)

            packed_idx = np.concatenate([j_idx, J + v_idx]).astype(np.int32)
            blend_w = np.concatenate([j_w, v_w]).astype(np.float32)
            np.add.at(w_sum_packed, packed_idx, np.maximum(blend_w, 0.0))
            patch_meta_tmp.append((region, j_idx, v_idx, packed_idx, blend_w))

        spectra, peaks, self.retention = {}, {}, {}
        # Pass 1B: fit local-frame-centered, boundary-tapered intrinsic Patch PCA (zero whole-head rigid leak!)
        for region, j_idx, v_idx, packed_idx, blend_w in patch_meta_tmp:
            region_joint_indices[region.name] = j_idx.tolist()
            region_vertex_indices[region.name] = v_idx.tolist()

            pts_all = packed_all[:, packed_idx, :]  # (N, K, 3)
            mean_pts = base_packed[packed_idx]      # (K, 3)
            w_norm = (blend_w / np.maximum(w_sum_packed[packed_idx], 1e-6)).astype(np.float32)  # (K,) in [0, 1]
            w_prob = w_norm / (float(w_norm.sum()) + 1e-8)

            # Remove per-sample weighted centroid (rigid whole-head translation lives in Gizmo, NOT local PCA!)
            cog = (w_prob[:, None] * mean_pts).sum(axis=0).astype(np.float32)
            cogs_all = np.tensordot(pts_all, w_prob, axes=([1], [0]))  # (N, 3)
            base_local = (mean_pts - cog[None, :]).astype(np.float32)
            K = len(packed_idx)

            patch_translations[region.name] = cogs_all - cog
            delta_local = (pts_all - cogs_all[:, None, :]) - base_local[None, :, :]
            # For registered heads, use the partition weights in the PCA metric.
            # The decoder already applies blend_w; undo the metric before decoding.
            registered = arch.body_vertex_indices is not None
            base_regions = set(arch.base_region_names) if arch.base_region_names else {"cranium"}
            if registered:
                metric = np.sqrt(np.maximum(w_norm, 1e-8))
                delta_local *= metric[None, :, None]
            elif len(regions) > 1 and region.name not in base_regions:
                delta_local = delta_local * w_norm[None, :, None]

            if N <= 1:
                # Single-archetype mode (N=1): 0 PCA modes; full Gizmo + Bone Proportions + Conform + RigLogic!
                modes = np.zeros((K * 3, 0), dtype=np.float32)
                coeffs = np.zeros((N, 0), dtype=np.float32)
                stds = np.zeros((0,), dtype=np.float32)
            else:
                X = delta_local.reshape(N, K * 3)
                _, S, Vt = np.linalg.svd(X, full_matrices=False)
                energy = S.astype(float) ** 2
                spectra[region.name] = energy / N
                rank = energy_rank(energy, self.cfg.variance_ratio)
                k = min(rank if self.cfg.min_relative_sigma else max(1, rank), self.cfg.max_patch_modes)
                modes = Vt[:k].T.astype(np.float32)
                coeffs = (X @ modes).astype(np.float32)
                if registered:
                    modes /= np.repeat(metric, 3)[:, None]
                    peer = neutral_pca_coeffs.get(region.symmetric_partner)
                    if peer is not None:
                        for i in range(min(peer.shape[1], k)):
                            if np.dot(peer[:, i], coeffs[:, i]) < 0:
                                modes[:, i] *= -1
                                coeffs[:, i] *= -1
                stds = np.std(coeffs, axis=0).astype(np.float32)

            if registered and self.cfg.min_relative_sigma and N > 1:
                gain = w_norm[len(j_idx):] * arch.attachment_weights[v_idx]
                magnitude = np.linalg.norm(modes.reshape(K, 3, len(stds))[len(j_idx):], axis=1)
                peaks[region.name] = stds * (gain[:, None] * magnitude).max(0, initial=0)
            neutral_pca_coeffs[region.name] = coeffs
            patches.append(
                PatchRegionModel(
                    name=region.name,
                    packed_indices=packed_idx,
                    blend_weights=blend_w,
                    center_of_gravity=cog,
                    base_points=base_local,
                    pca_modes=modes,
                    pca_stds=stds,
                    symmetric_partner=region.symmetric_partner,
                    gizmo_index=region.gizmo_vertex_index,
                )
            )

        if peaks:
            threshold = self.cfg.min_relative_sigma * np.ptp(arch.vertices, axis=0).max()
            selected = visible_axes(regions, spectra, peaks, threshold, self.retention)
            for p in patches:
                ids = selected[p.name]
                p.pca_modes = p.pca_modes[:, ids]
                p.pca_stds = p.pca_stds[ids]
                neutral_pca_coeffs[p.name] = neutral_pca_coeffs[p.name][:, ids]

        patch_model = PatchBlendModel(arch, J, base_packed, patches)

        # Global concatenated neutral PCA vector per identity (used by Semantics & Face Skinning PCA)
        all_neutral_concat = np.concatenate([neutral_pca_coeffs[p.name] for p in patches], axis=1).astype(np.float32)

        # Measure neutral reconstruction RMSE
        recon_errs = []
        for i in range(N):
            st = patch_model.create_state()
            for pi, p in enumerate(patches):
                st.pca_weights[pi] = neutral_pca_coeffs[p.name][i]
                st.translations[pi] = patch_translations[p.name][i]
            _, pv = patch_model.evaluate_state(st)
            recon_errs.append(float(np.sqrt(np.mean((pv - verts_all[i]) ** 2)) * 1000.0))
        neutral_rmse_mm = float(np.mean(recon_errs))

        # ------------------------------------------------------------------
        # Stage 1.5: Global Face Semantic Regressor
        # ------------------------------------------------------------------
        semantic_map: Optional[SemanticRegressor] = None
        common_sem_keys = (
            sorted(set.intersection(*(set(s.semantic_attributes.keys()) for s in dataset.samples)))
            if dataset.samples and all(len(s.semantic_attributes) > 0 for s in dataset.samples)
            else []
        )
        if common_sem_keys and all_neutral_concat.shape[1] > 0 and N >= 2:
            sem_samples = {
                k: np.array([s.semantic_attributes[k] for s in dataset.samples], dtype=np.float32)
                for k in common_sem_keys
            }
            semantic_map = SemanticRegressor.fit(sem_samples, all_neutral_concat, ridge_lambda=1e-2)

        # ------------------------------------------------------------------
        # Stage 2: Adaptive Face Skinning SparseMatrixPCA
        # ------------------------------------------------------------------
        face_skin_pca: Optional[SparseMatrixPCA] = None
        base_sw = arch.default_skin_weights.astype(np.float32)
        nz_v, nz_j = np.nonzero(base_sw > 1e-4)
        arch_d = np.linalg.norm(arch.vertices[nz_v] - arch_wj[nz_j], axis=1) + 0.015

        per_id_skin = np.zeros((N, V, J), dtype=np.float32)
        for i, s in enumerate(dataset.samples):
            if s.skin_weights is not None and not np.allclose(s.skin_weights, base_sw):
                per_id_skin[i] = s.skin_weights
            elif not self.cfg.train_face_skin_pca:
                per_id_skin[i] = base_sw
            else:
                d_i = np.linalg.norm(verts_all[i, nz_v] - joints_all[i, nz_j], axis=1) + 0.015
                ratio = np.clip((arch_d / d_i) ** 1.2, 0.5, 2.0)
                w_mat = np.zeros((V, J), dtype=np.float32)
                w_mat[nz_v, nz_j] = base_sw[nz_v, nz_j] * ratio
                rs = w_mat.sum(axis=1, keepdims=True)
                per_id_skin[i] = np.where(rs > 1e-8, w_mat / np.maximum(rs, 1e-8), base_sw)

        if self.cfg.train_face_skin_pca and all_neutral_concat.shape[1] > 0 and N >= 2 and float(np.max(np.abs(per_id_skin - per_id_skin[0:1]))) > 1e-6:
            # Build disjoint partition of vertices for SparseMatrixPCA
            assigned = set()
            rows_per_part = []
            for p in patches:
                part_v = [int(v) for v in region_vertex_indices[p.name] if int(v) not in assigned]
                if part_v:
                    rows_per_part.append(part_v)
                    assigned.update(part_v)
            rem = [v for v in range(V) if v not in assigned]
            if rem:
                rows_per_part.append(rem)
            face_skin_pca = SparseMatrixPCA.fit(
                per_id_skin,
                all_neutral_concat,
                rows_per_part=rows_per_part,
                support_threshold=1e-4,
                max_modes_per_part=3,
                variance_ratio=0.98,
            )

        # ------------------------------------------------------------------
        # Stage 3: Warm-Started Reverse RigLogic Compilation
        # ------------------------------------------------------------------
        compiler = ReverseRigCompiler(
            CompileRigConfig(joint_opt_steps=self.cfg.compile_base_joint_steps, device=self.cfg.device)
        )
        all_expr_names = list(schema.raw_control_names) + [r.name for r in schema.psd_rules]
        name_to_col = {n: idx for idx, n in enumerate(schema.raw_control_names)}
        for r in schema.psd_rules:
            name_to_col[r.name] = schema.num_raw_controls + r.psd_index

        # Pick identities that have expressions (cap for speed on huge datasets; warm-start from sample 0!)
        expr_sample_indices = [i for i, s in enumerate(dataset.samples) if len(s.expressions) > 0]
        compile_indices = expr_sample_indices[: self.cfg.max_identities_for_full_compile]

        per_id_jms: Dict[int, np.ndarray] = {}
        per_id_bms: Dict[int, np.ndarray] = {}
        compile_errs: List[float] = []
        warm_jm: Optional[np.ndarray] = None

        for rank, i in enumerate(compile_indices):
            sample = dataset.samples[i]
            j_i = joints_all[i]
            loc_t = np.array(
                [j_i[j] if p < 0 else (j_i[j] - j_i[p]) for j, p in enumerate(skel.parent_indices)],
                dtype=np.float32,
            )
            skel_i = SkeletonSpec(
                joint_names=list(skel.joint_names),
                parent_indices=list(skel.parent_indices),
                rest_local_translations=loc_t,
                rest_local_rotations_xyz=skel.rest_local_rotations_xyz.copy(),
                core_joint_indices=list(skel.core_joint_indices),
                dependent_joint_indices=list(skel.dependent_joint_indices),
                surface_joint_vertex_map=dict(skel.surface_joint_vertex_map),
            )
            rig_i, errs_i = compiler.compile(
                sample.neutral_vertices,
                arch.faces,
                skel_i,
                per_id_skin[i],
                schema,
                sample.expressions,
                warm_start_joint_matrix=warm_jm,
                override_steps=self.cfg.compile_base_joint_steps if rank == 0 else self.cfg.compile_per_id_joint_steps,
                archetype=arch,
            )
            jm_np = rig_i.joint_matrix.detach().cpu().numpy()
            bm_np = rig_i.blendshape_matrix.detach().cpu().numpy()
            if warm_jm is None:
                warm_jm = jm_np
            per_id_jms[i] = jm_np
            per_id_bms[i] = bm_np
            if errs_i:
                compile_errs.extend(errs_i.values())

        if per_id_jms:
            mean_jm = np.mean(np.stack(list(per_id_jms.values()), axis=0), axis=0).astype(np.float32)
            mean_bm = np.mean(np.stack(list(per_id_bms.values()), axis=0), axis=0).astype(np.float32)
        else:
            mean_jm = np.zeros((J * dof, schema.num_total_controls), dtype=np.float32)
            mean_bm = np.zeros((V * 3, schema.num_total_controls), dtype=np.float32)
        mean_j_world = base_packed[:J]
        mean_loc_t = np.array(
            [mean_j_world[j] if p < 0 else (mean_j_world[j] - mean_j_world[p]) for j, p in enumerate(skel.parent_indices)],
            dtype=np.float32,
        )
        mean_skel = SkeletonSpec(
            joint_names=list(skel.joint_names),
            parent_indices=list(skel.parent_indices),
            rest_local_translations=mean_loc_t,
            rest_local_rotations_xyz=skel.rest_local_rotations_xyz.copy(),
            core_joint_indices=list(skel.core_joint_indices),
            dependent_joint_indices=list(skel.dependent_joint_indices),
            surface_joint_vertex_map=dict(skel.surface_joint_vertex_map),
        )
        mean_rig = OpenRigLogic(
            neutral_vertices=base_packed[J:],
            faces=arch.faces,
            skeleton=mean_skel,
            skin_weights=per_id_skin.mean(axis=0, dtype=np.float64).astype(np.float32),
            schema=schema,
            joint_matrix=mean_jm,
            blendshape_matrix=mean_bm,
        )

        # ------------------------------------------------------------------
        # Stage 4: Per-Region GeneCode Calibrator (Neutral <-> Expressions)
        # ------------------------------------------------------------------
        region_blocks: Dict[str, Dict[str, np.ndarray]] = {}
        active_expr_names = [e for e in all_expr_names if any(e in dataset.samples[i].expressions for i in compile_indices)]
        for patch in patches:
            rname = patch.name
            r_joints = region_joint_indices[rname]
            r_verts = region_vertex_indices[rname]
            features = neutral_pca_coeffs[rname]
            blocks: Dict[str, np.ndarray] = {"neutral": features[compile_indices] if compile_indices else features}

            for ename in active_expr_names:
                col = name_to_col[ename]
                rows_e = []
                for i in compile_indices:
                    jm_i = per_id_jms[i][:, col].reshape(J, dof)
                    bm_i = per_id_bms[i][:, col].reshape(V, 3)
                    j_part = jm_i[r_joints].reshape(-1) if r_joints else np.zeros((0,), dtype=np.float32)
                    v_part = bm_i[r_verts].reshape(-1) if r_verts else np.zeros((0,), dtype=np.float32)
                    rows_e.append(np.concatenate([j_part, v_part], axis=0))
                blocks[ename] = np.stack(rows_e, axis=0).astype(np.float32)
            region_blocks[rname] = blocks

        gene_code = GeneCodeCalibrator.fit(
            region_blocks,
            expression_names=active_expr_names,
            max_gene_modes=self.cfg.max_gene_modes,
            variance_ratio=self.cfg.variance_ratio,
        )

        pkg = TrainedFacePackage(
            patch_model=patch_model,
            gene_code=gene_code,
            base_rig=mean_rig,
            expression_names=active_expr_names,
            region_joint_indices=region_joint_indices,
            region_vertex_indices=region_vertex_indices,
            face_skin_pca=face_skin_pca,
            semantic_map=semantic_map,
        )

        patch_counts = {p.name: p.pca_modes.shape[1] for p in patches}
        metrics = FaceTrainMetrics(
            num_identities=N,
            num_patches=len(patches),
            num_semantic_controls=len(semantic_map.semantic_names) if semantic_map else 0,
            patch_mode_counts=patch_counts,
            total_patch_dimensions=sum(patch_counts.values()),
            neutral_recon_rmse_mm=neutral_rmse_mm,
            mean_expression_compile_rmse_mm=float(np.mean(compile_errs)) if compile_errs else 0.0,
            num_calibrated_expressions=len(active_expr_names),
            face_skin_pca_modes=face_skin_pca.total_modes if face_skin_pca else 0,
        )
        return pkg, metrics
