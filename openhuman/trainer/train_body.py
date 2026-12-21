"""End-to-end Body Training Pipeline (MetaHuman-inspired, topology- & skeleton-agnostic).

Trains from any BodyDataset:
1. JointEstimator (sparse M_jv, M_jj)
2. Global + Regional Shape PCA (BodyModel)
3. Adaptive Skinning Weight SparseMatrixPCA (from GT weights or differentiable multi-pose LBS)
4. Adaptive RBF Corrective JointMatrix SparseMatrixPCA (from multi-pose ROM frames via DiffRBF + DiffLBS)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ..core.body_model import BodyModel
from ..core.joint_estimator import JointEstimator
from ..core.semantic_map import SemanticRegressor
from ..core.validator import DatasetValidator
from ..core.skinning import (
    compute_bind_matrices,
    forward_kinematics,
    inverse_lbs,
    lbs,
    RBFLogicLayer,
    TwistSwingLayer,
)
from ..core.sparse_pca import SparseMatrixPCA
from ..datasets.base import BodyDataset


@dataclass
class BodyTrainConfig:
    min_global_modes: int = 16
    max_global_modes: int = 32
    max_regional_modes: int = 6
    max_regional_joint_modes: int = 6  # Non-MHR rigs. MHR uses per-region DNA limits.
    variance_ratio: float = 0.9995
    joint_k_nearest: int = 24
    train_skin_pca: bool = True
    train_rbf_pca: bool = True
    synthesize_geometric_skin_variation: bool = True
    skin_opt_steps: int = 40
    rbf_opt_steps: int = 80
    rbf_lr: float = 0.003
    rbf_l2_reg: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class BodyTrainMetrics:
    num_identities: int
    num_global_modes: int
    num_semantic_controls: int
    regional_mode_counts: Dict[str, int]
    regional_joint_mode_counts: Dict[str, int]
    total_shape_dimensions: int
    total_skeleton_dimensions: int
    joint_estimator_rmse_mm: float
    skeleton_pca_rmse_mm: float
    shape_recon_rmse_mm: float
    skin_pca_modes: int
    rbf_pca_modes: int
    rbf_pose_rmse_before_mm: float
    rbf_pose_rmse_after_mm: float


# UE 5.9 body_model.dna local_joint counts, using the MHR region names.
_MHR_JOINT_LIMITS = dict(shoulders=3, pelvis=3, spine_03=1, neck_01=1,
                         bicep=1, forearm=1, thigh=1, calf=1, hand=11, foot=6)


def _mhr_joint_region(name: str) -> Optional[str]:
    # Each entry owns the translation of the distal endpoint.
    midline = {"root": "pelvis", "c_spine0": "pelvis", "c_spine1": "pelvis",
               "c_spine2": "pelvis", "c_spine3": "spine_03",
               "c_neck": "shoulders", "c_head": "neck_01"}
    if name in midline:
        return midline[name]
    if not name.startswith(("l_", "r_")):
        return None
    side, bone = name.split("_", 1)
    if bone in ("clavicle", "uparm"):
        return "shoulders"
    if bone == "upleg":
        return "pelvis"
    if bone.startswith(("thumb", "index", "middle", "ring", "pinky")):
        return "hand_" + side
    for region, bones in (("bicep", ("lowarm",)), ("forearm", ("wrist",)),
                          ("thigh", ("lowleg",)), ("calf", ("foot",)),
                          ("foot", ("talocrural", "subtalar", "transversetarsal", "ball"))):
        if bone in bones:
            return region + "_" + side
    return None


class BodyTrainer:
    """Trains a full parametric BodyModel + adaptive skinning + adaptive RBF on any custom dataset."""

    def __init__(self, config: Optional[BodyTrainConfig] = None):
        self.cfg = config or BodyTrainConfig()
        self.device = torch.device(self.cfg.device)

    def train(self, dataset: BodyDataset) -> Tuple[BodyModel, BodyTrainMetrics]:
        DatasetValidator.validate_body_dataset(dataset).raise_if_invalid()
        arch = dataset.archetype
        assert arch.skeleton is not None, "ArchetypeSpec must contain SkeletonSpec"
        skel = arch.skeleton
        N = dataset.num_samples
        V = arch.num_vertices
        J = skel.num_joints

        verts_all = dataset.neutral_vertices_array()  # (N, V, 3)
        joints_all = dataset.world_joints_array()  # (N, J, 3) or None

        # If GT world joints were not provided, synthesize them by transferring archetype joints via nearest verts
        if joints_all is None:
            arch_bind = forward_kinematics(
                torch.tensor(skel.rest_local_translations),
                torch.tensor(skel.rest_local_rotations_xyz),
                skel.parent_indices,
            ).numpy()
            arch_wj = arch_bind[:, :3, 3]
            joints_all = np.zeros((N, J, 3), dtype=np.float32)
            for j in range(J):
                nn_idx = np.argsort(np.linalg.norm(arch.vertices - arch_wj[j], axis=1))[:8]
                d = np.linalg.norm(arch.vertices[nn_idx] - arch_wj[j], axis=1)
                w = np.exp(-((d / (d.mean() + 1e-6)) ** 2))
                w /= w.sum()
                joints_all[:, j, :] = np.tensordot(verts_all[:, nn_idx, :], w, axes=([1], [0]))

        # ------------------------------------------------------------------
        # Stage 1: JointEstimator (sparse M_jv, M_jj)
        # ------------------------------------------------------------------
        joint_estimator = JointEstimator.fit(
            verts_all,
            joints_all,
            skel,
            k_nearest_vertices=self.cfg.joint_k_nearest,
        )
        pred_j = np.stack([joint_estimator.estimate_world_positions(verts_all[i]) for i in range(N)], axis=0)
        je_rmse_mm = float(np.sqrt(np.mean((pred_j - joints_all) ** 2)) * 1000.0)

        # ------------------------------------------------------------------
        # Stage 2A: MetaHuman Bottom-Up Per-Region Skeleton PCA (local_joint_<r>_*)
        # ------------------------------------------------------------------
        mean_v = verts_all.mean(axis=0).astype(np.float32)  # (V, 3)
        base_sw = (
            arch.default_skin_weights.astype(np.float32)
            if arch.default_skin_weights is not None
            else np.ones((V, J), dtype=np.float32) / max(J, 1)
        )

        # Compute per-identity local bind bone translations t_all (N, J, 3) in PARENT'S ORIENTED BIND FRAME!
        # Mirrors UE 5.9 body_model.dna JointMatrix: t_local[j] = R_world_rest[parent(j)]^T @ (J[j] - J[parent(j)])
        rest_t0_t = torch.tensor(skel.rest_local_translations, dtype=torch.float32)
        rest_r0_t = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32)
        R_rest_w = forward_kinematics(rest_t0_t, rest_r0_t, skel.parent_indices)[:, :3, :3].numpy().astype(np.float32)  # (J, 3, 3)
        t_all = np.zeros((N, J, 3), dtype=np.float32)
        for j, p in enumerate(skel.parent_indices):
            if p < 0:
                t_all[:, j, :] = joints_all[:, j, :]
            else:
                # (N, 3) @ R_rest_w[p] == (R_rest_w[p].T @ (J_j - J_p).T).T
                t_all[:, j, :] = (joints_all[:, j, :] - joints_all[:, p, :]) @ R_rest_w[p]
        mean_lt = t_all.mean(axis=0).astype(np.float32)  # (J, 3)

        # Build partition-of-unity soft region masks m_norm (R, V)
        regions = arch.regions
        if not regions:
            from ..core.specs import PatchSpec
            regions = [PatchSpec("body", np.arange(V, dtype=np.int32), np.ones(V, dtype=np.float32))]

        R = len(regions)
        raw_masks = np.zeros((R, V), dtype=np.float32)
        for r_i, region in enumerate(regions):
            raw_masks[r_i, region.vertex_indices] = np.maximum(region.weights.astype(np.float32), 0.0)
        mask_sum = raw_masks.sum(axis=0)
        uncovered = mask_sum < 1e-6
        if np.any(uncovered):
            # Assign any uncovered vertices to their nearest region centroid
            reg_centers = np.stack([mean_v[r.vertex_indices].mean(axis=0) for r in regions], axis=0)
            uv_pts = mean_v[uncovered]
            nearest_r = np.argmin(np.linalg.norm(uv_pts[:, None, :] - reg_centers[None, :, :], axis=2), axis=1)
            uncov_idx = np.where(uncovered)[0]
            raw_masks[nearest_r, uncov_idx] = 1.0
            mask_sum = raw_masks.sum(axis=0)
        norm_masks = raw_masks / np.maximum(mask_sum[None, :], 1e-8)  # exact sum_r norm_masks[r, v] == 1.0!

        # Partition non-root bones disjointly across regions via skinning-mask affinity
        region_to_joints: Dict[str, List[int]] = {r.name: [] for r in regions}
        joint_region_map: Dict[int, int] = {}
        reg_name_to_idx = {r.name: i for i, r in enumerate(regions)}
        jname_to_idx = {n: i for i, n in enumerate(skel.joint_names)}

        def _mirror_joint_name(jn: str) -> Optional[str]:
            if jn.endswith(".L"):
                cand = jn[:-2] + ".R"
                return cand if cand in jname_to_idx else None
            if jn.endswith(".R"):
                cand = jn[:-2] + ".L"
                return cand if cand in jname_to_idx else None
            if jn.endswith("_l"):
                cand = jn[:-2] + "_r"
                return cand if cand in jname_to_idx else None
            if jn.endswith("_r"):
                cand = jn[:-2] + "_l"
                return cand if cand in jname_to_idx else None
            if jn.startswith("l_"):
                cand = "r_" + jn[2:]
                return cand if cand in jname_to_idx else None
            if jn.startswith("r_"):
                cand = "l_" + jn[2:]
                return cand if cand in jname_to_idx else None
            return None

        mean_j = joints_all.mean(axis=0).astype(np.float32)  # (J, 3)
        reg_centroids = np.stack([mean_v[r.vertex_indices].mean(axis=0) for r in regions], axis=0)

        # Pure local_shape surface transition regions matching UE 5.9 `body_model.dna`:
        # Structural limb/torso bones belong to the 16 structural `local_joint` regions (bicep/upperarm,
        # forearm, hand, thigh, calf, foot, shoulders, neck_01, spine_03, pelvis), while helper bones
        # (like `l_breast_helper`, `l_elbow_corr`, `l_glute_helper`) remain on their own local region!
        _SHAPE_ONLY_REGIONS = {
            "head", "spine_04", "back", "gluteus", "groin",
            "elbow_l", "elbow_r", "wrist_l", "wrist_r", "knee_l", "knee_r",
            "breast_l", "breast_r",
        }
        structural_reg_mask = np.array([r.name not in _SHAPE_ONLY_REGIONS for r in regions], dtype=bool)
        has_structural_subset = bool(structural_reg_mask.any())

        def _joint_own_region(j_id: int, structural: bool = False) -> int:
            # Include direct `twist` children's skin weights when a parent joint delegates skinning
            # to procedural twist chains (e.g. Meta MHR `l_uparm`/`l_lowarm`/`l_upleg`/`l_lowleg`/`c_neck`)!
            w_j = base_sw[:, j_id].copy()
            for ch in range(J):
                if skel.parent_indices[ch] == j_id and "twist" in skel.joint_names[ch].lower():
                    w_j += base_sw[:, ch]
            if float(w_j.sum()) > 1e-5:
                scores = norm_masks @ w_j
                if structural and has_structural_subset:
                    scores = np.where(structural_reg_mask, scores, -1.0)
                return int(np.argmax(scores))
            dists = np.linalg.norm(reg_centroids - mean_j[j_id][None, :], axis=1)
            if structural and has_structural_subset:
                dists = np.where(structural_reg_mask, dists, 1e9)
            return int(np.argmin(dists))

        # CRITICAL KINEMATIC RULE (1:1 aligned with UE 5.9 BodyShapeEditor):
        # A structural joint's `local_translation = J[j] - J[parent(j)]` IS the bone-segment length
        # of its PARENT bone (e.g. `l_lowarm`'s offset from `l_uparm` is the UPPERARM length!).
        # Assigning structural chain joints to their PARENT's anatomical region ensures that scaling
        # `bicep_l` / `upperarm_l` pushes `l_lowarm + forearm + hand` rigidly outward via FK with ZERO elbow pinching!
        # (Leaf/helper/surface bones like `l_breast_helper` keep their own anatomical region.)
        child_counts = np.zeros(J, dtype=np.int32)
        for p_idx in skel.parent_indices:
            if 0 <= p_idx < J:
                child_counts[p_idx] += 1

        is_mhr = arch.name.startswith("meta_mhr")
        core = set(joint_estimator.core_joints)
        for j in range(1, J):
            if j not in core:
                continue
            if is_mhr:
                owner = _mhr_joint_region(skel.joint_names[j])
                if owner:
                    region_to_joints[owner].append(j)
                continue
            p = skel.parent_indices[j]
            jn_l = skel.joint_names[j].lower()
            is_helper = (
                skel.is_bd_corrective(j)
                or ("_helper" in jn_l)
                or ("_corr" in jn_l)
                or (j in skel.surface_joint_vertex_map)
            )
            if is_helper:
                best_r = _joint_own_region(j, structural=False)
            elif p <= 0 or ("clavicle" in jn_l):
                # Root-parented entry joints and clavicles belong to their own structural region (e.g. clavicle -> shoulders)
                best_r = _joint_own_region(j, structural=True)
            else:
                # Assign by PARENT segment's structural region whenever parent is a non-root anatomical bone
                # (so `l_lowarm` -> `bicep_l`, `l_wrist` -> `forearm_l`, `l_lowleg` -> `thigh_l`, `l_foot` -> `calf_l`!)
                p_name_l = skel.joint_names[p].lower()
                if p_name_l in ("root", "body_world"):
                    best_r = _joint_own_region(j, structural=True)
                else:
                    best_r = _joint_own_region(p, structural=True)
            joint_region_map[j] = best_r
            region_to_joints[regions[best_r].name].append(j)

        # In bilateral mode, ensure paired L/R regions own exact mirrored joint lists (strictly disjoint from other regions!)
        is_bilateral = (getattr(arch, "symmetry_mode", "bilateral") or "bilateral").lower() == "bilateral"
        reg_by_name = {r.name: r for r in regions}
        if is_bilateral:
            seen_pair_j: set = set()
            for r in regions:
                p = r.symmetric_partner
                if not p or p == r.name or p not in reg_by_name or r.name in seen_pair_j:
                    continue
                seen_pair_j.add(r.name)
                seen_pair_j.add(p)
                l_list: List[int] = []
                r_list: List[int] = []
                used_l: set = set()
                for ji in region_to_joints[r.name]:
                    mjn = _mirror_joint_name(skel.joint_names[ji])
                    if mjn is not None and jname_to_idx[mjn] in core:
                        mji = jname_to_idx[mjn]
                        if ji not in used_l:
                            l_list.append(ji)
                            r_list.append(mji)
                            used_l.add(ji)
                for mji in region_to_joints[p]:
                    mjn = _mirror_joint_name(skel.joint_names[mji])
                    if mjn is not None and jname_to_idx[mjn] in core:
                        ji = jname_to_idx[mjn]
                        if ji not in used_l:
                            l_list.append(ji)
                            r_list.append(mji)
                            used_l.add(ji)
                if l_list and len(l_list) == len(r_list):
                    claimed = set(l_list) | set(r_list)
                    for other_rn in list(region_to_joints.keys()):
                        if other_rn not in (r.name, p):
                            region_to_joints[other_rn] = [x for x in region_to_joints[other_rn] if x not in claimed]
                    region_to_joints[r.name] = l_list
                    region_to_joints[p] = r_list

        regional_joint_bases: Dict[str, np.ndarray] = {}
        regional_joint_stds: Dict[str, np.ndarray] = {}
        c_joint_by_region: Dict[str, np.ndarray] = {}
        c_joint_blocks: List[np.ndarray] = []
        raw_joint_names: List[str] = []

        up_ax = 1 if arch.up_axis.upper() == "Y" else 2
        t_hat_all = np.repeat(mean_lt[None, :, :], N, axis=0)
        # Match runtime floor-grounding exactly: keep root vertical height `up_ax` while keeping X/Z at mean_lt[0]
        t_hat_all[:, 0, up_ax] = t_all[:, 0, up_ax]

        # In MHR the zero-offset wrist is a child of a coincident twist node.
        # Fit the core elbow-to-wrist vector, then expand onto the actual rig.
        wrist_parents = {}
        if is_mhr:
            t_all = t_all.copy()
            for side in ("l", "r"):
                wrist = jname_to_idx[side + "_wrist"]
                twist = skel.parent_indices[wrist]
                elbow = skel.parent_indices[twist]
                wrist_parents[wrist] = twist
                t_all[:, wrist] = (joints_all[:, wrist] - joints_all[:, elbow]) @ R_rest_w[elbow]
            rig_mean = mean_lt
            mean_lt = t_all.mean(axis=0)

        def _fit_joint_pca_basis(region_name: str, dt_mat: np.ndarray, mean_dirs: np.ndarray) -> np.ndarray:
            """Use constrained axial projection for single-length MHR channels."""
            limit = self.cfg.max_regional_joint_modes
            if is_mhr:
                part = region_name[:-2] if region_name.endswith(("_l", "_r")) else region_name
                limit = _MHR_JOINT_LIMITS[part]
                if limit > 1:
                    # Keep only observed dimensions, never amplify numerical noise.
                    _, singular, vt = np.linalg.svd(dt_mat, full_matrices=False)
                    rank = int(np.sum(singular > 1e-6 * np.sqrt(len(dt_mat))))
                    return vt[:min(limit, rank)].T.copy()
            norms = np.linalg.norm(mean_dirs, axis=1, keepdims=True)
            unit_dirs = np.where(norms > 1e-6, mean_dirs / np.maximum(norms, 1e-6), 0.0)
            d_len = unit_dirs.reshape(-1).astype(np.float32)
            d_len_norm = float(np.linalg.norm(d_len))
            basis_cols: List[np.ndarray] = []
            if d_len_norm > 1e-6:
                d_len /= d_len_norm
                c0 = dt_mat @ d_len
                if float(np.std(c0)) > 1e-6:
                    basis_cols.append(d_len)
                    dt_rem = dt_mat - np.outer(c0, d_len)
                else:
                    dt_rem = dt_mat
            else:
                dt_rem = dt_mat

            rem_slots = max(0, limit - len(basis_cols))
            if rem_slots > 0 and float(np.sum(dt_rem ** 2)) > 1e-12:
                _, Sj, Vtj = np.linalg.svd(dt_rem, full_matrices=False)
                ej = Sj ** 2
                tot_j = float(ej.sum()) + 1e-12
                kj = int(np.searchsorted(np.cumsum(ej) / tot_j, 0.995) + 1)
                kj = min(kj, rem_slots, Vtj.shape[0])
                for m_i in range(kj):
                    col_v = Vtj[m_i].astype(np.float32)
                    if float(np.std(dt_rem @ col_v)) > 1e-6:
                        basis_cols.append(col_v)
            if not basis_cols:
                return np.zeros((dt_mat.shape[1], 0), dtype=np.float32)
            return np.stack(basis_cols, axis=1).astype(np.float32)

        # Fit mirror-canonical bilateral joint bases first so L & R share EXACT X-mirrored bases & signs!
        fitted_j_regions: set = set()
        for region in regions:
            rname = region.name
            if rname in fitted_j_regions:
                continue
            j_list = region_to_joints[rname]
            pname = region.symmetric_partner
            if (
                is_bilateral
                and pname
                and pname != rname
                and pname in reg_by_name
                and pname not in fitted_j_regions
                and len(j_list) > 0
                and len(j_list) == len(region_to_joints[pname])
            ):
                p_list = region_to_joints[pname]
                dt_l = (t_all[:, j_list, :] - mean_lt[None, j_list, :]).astype(np.float32)  # (N, |Jr|, 3)
                dt_r = (t_all[:, p_list, :] - mean_lt[None, p_list, :]).astype(np.float32)
                # Exact orientation-invariant bilateral mirror operator between right parent frame and left parent frame:
                #   M_R2L[k] = R_pL^T @ diag(-1, 1, 1) @ R_pR   (reduces to diag(-1,1,1) when R=I, AND handles UE 5.9
                #   behavior-mirrored X-down-bone frames automatically with 100% geometric exactness!)
                Sx = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
                M_r2l = np.zeros((len(j_list), 3, 3), dtype=np.float32)
                for loc_k, (jl_idx, jr_idx) in enumerate(zip(j_list, p_list)):
                    pl = skel.parent_indices[wrist_parents.get(jl_idx, jl_idx)]
                    pr = skel.parent_indices[wrist_parents.get(jr_idx, jr_idx)]
                    Rpl = R_rest_w[pl] if pl >= 0 else np.eye(3, dtype=np.float32)
                    Rpr = R_rest_w[pr] if pr >= 0 else np.eye(3, dtype=np.float32)
                    M_r2l[loc_k] = (Rpl.T @ Sx @ Rpr).astype(np.float32)
                dt_r_mir = np.einsum("kij,nkj->nki", M_r2l, dt_r).astype(np.float32)
                dt_pool = np.concatenate([dt_l, dt_r_mir], axis=0).reshape(2 * N, len(j_list) * 3)
                mean_dirs_l = mean_lt[j_list].copy()
                mean_dirs_r_mir = np.einsum("kij,kj->ki", M_r2l, mean_lt[p_list]).astype(np.float32)
                mean_dirs_sym = 0.5 * (mean_dirs_l + mean_dirs_r_mir)
                B_l = _fit_joint_pca_basis(rname, dt_pool, mean_dirs_sym)  # (3|Jr|, K_jr)
                K_jr = B_l.shape[1]
                if K_jr > 0:
                    B_l_3d = B_l.reshape(len(j_list), 3, K_jr)
                    # Exact L->R mirror: M_L2R = M_R2L^T = R_pR^T @ Sx @ R_pL
                    B_r_3d = np.einsum("kji,kjm->kim", M_r2l, B_l_3d).astype(np.float32)
                    B_r = B_r_3d.reshape(len(j_list) * 3, K_jr)
                    C_l_raw = (dt_l.reshape(N, -1) @ B_l).astype(np.float32)
                    C_r_raw = (dt_r.reshape(N, -1) @ B_r).astype(np.float32)
                    # UE 5.9 MetaHuman Whitened Local Joint PCA (1.0 = 1σ):
                    # Absorb symmetric σ_{r,k} into JointMatrix columns so every local_joint raw control is unit-variance!
                    std_sym = np.maximum(0.5 * (np.std(C_l_raw, axis=0) + np.std(C_r_raw, axis=0)), 1e-6).astype(np.float32)
                    B_l_w = B_l * std_sym[None, :]
                    B_r_w = B_r * std_sym[None, :]
                    C_l = (C_l_raw / std_sym[None, :]).astype(np.float32)
                    C_r = (C_r_raw / std_sym[None, :]).astype(np.float32)
                    full_l = np.zeros((J, 3, K_jr), dtype=np.float32)
                    full_l[j_list] = B_l_w.reshape(len(j_list), 3, K_jr)
                    full_r = np.zeros((J, 3, K_jr), dtype=np.float32)
                    full_r[p_list] = B_r_w.reshape(len(p_list), 3, K_jr)
                    regional_joint_bases[rname] = full_l.reshape(J * 3, K_jr)
                    regional_joint_bases[pname] = full_r.reshape(J * 3, K_jr)
                    regional_joint_stds[rname] = np.ones(K_jr, dtype=np.float32)
                    regional_joint_stds[pname] = np.ones(K_jr, dtype=np.float32)
                    c_joint_by_region[rname] = C_l
                    c_joint_by_region[pname] = C_r
                    t_hat_all[:, j_list, :] += (C_l @ B_l_w.T).reshape(N, len(j_list), 3)
                    t_hat_all[:, p_list, :] += (C_r @ B_r_w.T).reshape(N, len(p_list), 3)
                else:
                    regional_joint_bases[rname] = np.zeros((J * 3, 0), dtype=np.float32)
                    regional_joint_bases[pname] = np.zeros((J * 3, 0), dtype=np.float32)
                    regional_joint_stds[rname] = np.zeros((0,), dtype=np.float32)
                    regional_joint_stds[pname] = np.zeros((0,), dtype=np.float32)
                fitted_j_regions.add(rname)
                fitted_j_regions.add(pname)
                continue

            if not j_list:
                regional_joint_bases[rname] = np.zeros((J * 3, 0), dtype=np.float32)
                regional_joint_stds[rname] = np.zeros((0,), dtype=np.float32)
                fitted_j_regions.add(rname)
                continue

            dt_r_arr = (t_all[:, j_list, :] - mean_lt[None, j_list, :]).copy()
            # Midline regions (spine/neck/head/pelvis) in bilateral mode: zero pure WORLD lateral X noise on unpaired midline joints
            if is_bilateral and not pname:
                for loc_k, ji in enumerate(j_list):
                    if _mirror_joint_name(skel.joint_names[ji]) is None:
                        pj = skel.parent_indices[ji]
                        Rp = R_rest_w[pj] if pj >= 0 else np.eye(3, dtype=np.float32)
                        dt_w = dt_r_arr[:, loc_k, :] @ Rp.T
                        dt_w[:, 0] = 0.0
                        dt_r_arr[:, loc_k, :] = dt_w @ Rp
            dt_r_flat = dt_r_arr.reshape(N, len(j_list) * 3).astype(np.float32)
            if float(np.sum(dt_r_flat ** 2)) <= 1e-12:
                regional_joint_bases[rname] = np.zeros((J * 3, 0), dtype=np.float32)
                regional_joint_stds[rname] = np.zeros((0,), dtype=np.float32)
                fitted_j_regions.add(rname)
                continue

            B_loc = _fit_joint_pca_basis(rname, dt_r_flat, mean_lt[j_list].copy())
            if B_loc.shape[1] == 0:
                regional_joint_bases[rname] = np.zeros((J * 3, 0), dtype=np.float32)
                regional_joint_stds[rname] = np.zeros((0,), dtype=np.float32)
                fitted_j_regions.add(rname)
                continue

            C_loc_raw = (dt_r_flat @ B_loc).astype(np.float32)
            # UE 5.9 Whitened Local Joint PCA (1.0 = 1σ): absorb σ into JointMatrix columns
            std_loc = np.maximum(np.std(C_loc_raw, axis=0), 1e-6).astype(np.float32)
            B_loc_w = B_loc * std_loc[None, :]
            C_loc = (C_loc_raw / std_loc[None, :]).astype(np.float32)
            full_jb = np.zeros((J, 3, B_loc.shape[1]), dtype=np.float32)
            full_jb[j_list] = B_loc_w.reshape(len(j_list), 3, B_loc.shape[1])
            regional_joint_bases[rname] = full_jb.reshape(J * 3, B_loc.shape[1])
            regional_joint_stds[rname] = np.ones(B_loc.shape[1], dtype=np.float32)
            c_joint_by_region[rname] = C_loc
            t_hat_all[:, j_list, :] += (C_loc @ B_loc_w.T).reshape(N, len(j_list), 3)
            fitted_j_regions.add(rname)

        if is_mhr:
            mean_lt = rig_mean
            for wrist, twist in wrist_parents.items():
                t_all[:, wrist] = (joints_all[:, wrist] - joints_all[:, twist]) @ R_rest_w[twist]
            # Compile dependent shaft translations into the same raw columns.
            # No helper coordinates enter the covariance or add coefficients.
            t_hat_all[:, 1:] = mean_lt[None, 1:]
            for region_name, basis in regional_joint_bases.items():
                if not basis.shape[1]:
                    continue
                offsets = basis.reshape(J, 3, -1)
                for wrist, twist in wrist_parents.items():
                    offsets[twist] = offsets[wrist]
                    offsets[wrist] = 0
                for j in skel.dependent_joint_indices:
                    if "twist" not in skel.joint_names[j] or j in wrist_parents.values():
                        continue
                    for end in np.flatnonzero(joint_estimator.joint_joint_matrix[:, j]):
                        if end != skel.parent_indices[j]:
                            src = wrist_parents.get(end, end)
                            offsets[j] += joint_estimator.joint_joint_matrix[end, j] * offsets[src]
                t_hat_all += (c_joint_by_region[region_name] @ basis.T).reshape(N, J, 3)

        # Assemble c_joint_blocks & raw_joint_names strictly in archetype region order
        for region in regions:
            rname = region.name
            if rname in c_joint_by_region:
                C_loc = c_joint_by_region[rname]
                c_joint_blocks.append(C_loc)
                for k_i in range(C_loc.shape[1]):
                    raw_joint_names.append(f"local_joint_{rname}_{k_i}")

        skel_pca_rmse_mm = float(np.sqrt(np.mean((t_hat_all[:, 1:] - t_all[:, 1:]) ** 2)) * 1000.0)

        # ------------------------------------------------------------------
        # Stage 2B: Skeleton-Factorized Soft-Tissue Shape PCA (local_<r>_*, BlendshapeMatrix)
        # ------------------------------------------------------------------
        rest_r_t = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32, device=self.device)
        mean_lt_t = torch.tensor(mean_lt, dtype=torch.float32, device=self.device)
        _, inv_bind_mean = compute_bind_matrices(mean_lt_t, rest_r_t, skel.parent_indices)
        sw_t = torch.tensor(base_sw, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            v_all_t = torch.tensor(verts_all, dtype=torch.float32, device=self.device)
            t_hat_t = torch.tensor(t_hat_all, dtype=torch.float32, device=self.device)
            bind_hat = forward_kinematics(t_hat_t, rest_r_t.unsqueeze(0).expand(N, -1, -1), skel.parent_indices)
            v_soft_all = inverse_lbs(v_all_t, sw_t, bind_hat, inv_bind_mean.unsqueeze(0).expand(N, -1, -1, -1)).cpu().numpy()

        mean_v_soft = v_soft_all.mean(axis=0).astype(np.float32)
        delta_soft = (v_soft_all - mean_v_soft[None, :, :]).astype(np.float32)  # (N, V, 3)

        regional_bases: Dict[str, np.ndarray] = {}
        regional_stds: Dict[str, np.ndarray] = {}
        c_shape_by_region: Dict[str, np.ndarray] = {}
        c_shape_blocks: List[np.ndarray] = []
        raw_shape_names: List[str] = []

        for r_i, region in enumerate(regions):
            rname = region.name
            reg_data = delta_soft * norm_masks[r_i][None, :, None]
            R_flat = reg_data.reshape(N, V * 3)
            _, Sr, Vtr = np.linalg.svd(R_flat, full_matrices=False)
            er = Sr ** 2
            if float(er.sum()) <= 1e-12:
                regional_bases[rname] = np.zeros((V * 3, 0), dtype=np.float32)
                regional_stds[rname] = np.zeros((0,), dtype=np.float32)
                continue
            kr = int(np.searchsorted(np.cumsum(er) / float(er.sum()), 0.995) + 1)
            kr = max(1, min(kr, self.cfg.max_regional_modes, Vtr.shape[0]))
            rb = Vtr[:kr].T.astype(np.float32)  # (3V, kr)
            rc = (R_flat @ rb).astype(np.float32)  # (N, kr)
            regional_bases[rname] = rb
            regional_stds[rname] = np.std(rc, axis=0).astype(np.float32)
            c_shape_by_region[rname] = rc

        # Align bilateral L/R shape PCA mode counts & SVD eigenvector signs, then apply UE 5.9 Whitening (1.0 = 1σ):
        # Absorb σ_{r,k} directly into BlendshapeMatrix columns so EVERY local_<r>_k raw control has unit variance (std=1.0),
        # matching UE 5.9 body_model.dna (`||B_col||` decays smoothly by mode while `raw = 1.0` == +1σ)!
        whitened_s_regions: set = set()
        if is_bilateral:
            for r in regions:
                p = r.symmetric_partner
                if not p or p == r.name or p not in c_shape_by_region or r.name not in c_shape_by_region or r.name in whitened_s_regions:
                    continue
                whitened_s_regions.add(r.name)
                whitened_s_regions.add(p)
                cl = c_shape_by_region[r.name]
                cr = c_shape_by_region[p]
                k_common = min(cl.shape[1], cr.shape[1])
                if cl.shape[1] != k_common:
                    regional_bases[r.name] = regional_bases[r.name][:, :k_common]
                    cl = cl[:, :k_common]
                if cr.shape[1] != k_common:
                    regional_bases[p] = regional_bases[p][:, :k_common]
                    cr = cr[:, :k_common]
                for k_m in range(k_common):
                    if float(np.dot(cl[:, k_m], cr[:, k_m])) < 0.0:
                        regional_bases[p][:, k_m] *= -1.0
                        cr[:, k_m] *= -1.0
                std_sym = np.maximum(0.5 * (np.std(cl, axis=0) + np.std(cr, axis=0)), 1e-6).astype(np.float32)
                regional_bases[r.name] = (regional_bases[r.name] * std_sym[None, :]).astype(np.float32)
                regional_bases[p] = (regional_bases[p] * std_sym[None, :]).astype(np.float32)
                c_shape_by_region[r.name] = (cl / std_sym[None, :]).astype(np.float32)
                c_shape_by_region[p] = (cr / std_sym[None, :]).astype(np.float32)
                regional_stds[r.name] = np.ones(k_common, dtype=np.float32)
                regional_stds[p] = np.ones(k_common, dtype=np.float32)

        for region in regions:
            rname = region.name
            if rname in c_shape_by_region and rname not in whitened_s_regions:
                rc = c_shape_by_region[rname]
                std_s = np.maximum(np.std(rc, axis=0), 1e-6).astype(np.float32)
                regional_bases[rname] = (regional_bases[rname] * std_s[None, :]).astype(np.float32)
                c_shape_by_region[rname] = (rc / std_s[None, :]).astype(np.float32)
                regional_stds[rname] = np.ones(rc.shape[1], dtype=np.float32)
                whitened_s_regions.add(rname)

        for region in regions:
            rname = region.name
            if rname in c_shape_by_region:
                rc = c_shape_by_region[rname]
                c_shape_blocks.append(rc)
                for k_i in range(rc.shape[1]):
                    raw_shape_names.append(f"local_{rname}_{k_i}")

        # ------------------------------------------------------------------
        # Stage 2C: UE 5.9 Exact Whitened Second-Level Global PCA (guiToRaw A_global & Pseudoinverse M_r2g)
        # ------------------------------------------------------------------
        C_joint_all = np.concatenate(c_joint_blocks, axis=1) if c_joint_blocks else np.zeros((N, 0), dtype=np.float32)
        C_shape_all = np.concatenate(c_shape_blocks, axis=1) if c_shape_blocks else np.zeros((N, 0), dtype=np.float32)
        R_all = np.concatenate([C_joint_all, C_shape_all], axis=1).astype(np.float32)  # (N, N_raw), each col std == 1.0!
        N_raw_joint = C_joint_all.shape[1]
        N_raw = R_all.shape[1]
        raw_control_names = raw_joint_names + raw_shape_names

        # In bilateral mode, strictly symmetrize L/R pairs before Second-Level Global SVD (mirrors UE 5.9 body_model.dna!)
        # Guarantee: NO global_0..G mode can ever introduce L/R leg-length or arm-length asymmetry!
        R_for_global = R_all.copy()
        if is_bilateral and N_raw > 0:
            rname_to_raw_idx = {n: i for i, n in enumerate(raw_control_names)}
            seen_g_pair: set = set()
            for r in regions:
                p = r.symmetric_partner
                if not p or p == r.name or p not in reg_by_name or r.name in seen_g_pair:
                    continue
                seen_g_pair.add(r.name)
                seen_g_pair.add(p)
                for prefix in ("local_joint_", "local_"):
                    k_i = 0
                    while True:
                        nl = f"{prefix}{r.name}_{k_i}"
                        nr = f"{prefix}{p}_{k_i}"
                        if nl in rname_to_raw_idx and nr in rname_to_raw_idx:
                            il, ir = rname_to_raw_idx[nl], rname_to_raw_idx[nr]
                            avg = 0.5 * (R_for_global[:, il] + R_for_global[:, ir])
                            R_for_global[:, il] = avg
                            R_for_global[:, ir] = avg
                            k_i += 1
                        else:
                            break

        # Exact UE 5.9 Whitened Two-Level SVD (ZERO ad-hoc magic exponents or weights!):
        #   Every column of R_centered is ALREADY dimensionless z-score (mean=0, std=1.0), so all regions
        #   and all skeleton/soft-tissue channels participate on an exact equal statistical footing:
        #     R_centered = U Σ V^T
        #     G = sqrt(N) * U[:, :k_g]                   => (1/N) G^T G = I, std(global_k) == 1.0!
        #     A_global = (1/N) R_centered^T G = V Σ / sqrt(N)
        #   Guaranteed properties (1:1 aligned with UE 5.9 body_model.dna):
        #     1) ||A_global[i, :]||_2 = sqrt(R_i^2) <= 1.0 for EVERY raw control i (explained variance ratio!)
        #     2) M_r2g = (A^T A)^-1 A^T satisfies R_centered @ M_r2g^T == G identically!
        #     3) Every GUI control (global_* and local_*) is in unified 1.0 = 1σ units => gwm = 0.33 / 1.0 directly!
        R_centered = (R_for_global - R_for_global.mean(axis=0, keepdims=True)).astype(np.float64)
        Ug, Sg, Vtg = np.linalg.svd(R_centered, full_matrices=False)
        eg = Sg ** 2
        tot_g = float(eg.sum()) + 1e-12
        k_g = int(np.searchsorted(np.cumsum(eg) / tot_g, self.cfg.variance_ratio) + 1)
        # Drop degenerate near-zero singular modes (sigma / sqrt(N) < 0.25) above min_global_modes to keep M_r2g well-conditioned
        s_rms = Sg / np.sqrt(max(float(N), 1.0))
        k_well = int(np.sum(s_rms >= 0.25))
        k_max_eff = min(self.cfg.max_global_modes, Vtg.shape[0])
        k_min_eff = min(self.cfg.min_global_modes, Vtg.shape[0])
        k_g = max(k_min_eff, min(k_g, max(k_well, k_min_eff), k_max_eff))

        # gui_to_raw_global A_global (N_raw, k_g) = (1 / sqrt(N)) * V[:, :k_g] * Sigma[:k_g]
        inv_sqrt_n = 1.0 / np.sqrt(max(float(N), 1.0))
        A_global = (Vtg[:k_g].T * (Sg[:k_g] * inv_sqrt_n)[None, :]).astype(np.float32)
        # Exact bilateral symmetry polish on A_global (eliminates floating-point 1e-7 drift between L & R)
        if is_bilateral and N_raw > 0:
            rname_to_raw_idx = {n: i for i, n in enumerate(raw_control_names)}
            seen_a_pair: set = set()
            for r in regions:
                p = r.symmetric_partner
                if not p or p == r.name or p not in reg_by_name or r.name in seen_a_pair:
                    continue
                seen_a_pair.add(r.name)
                seen_a_pair.add(p)
                for prefix in ("local_joint_", "local_"):
                    k_i = 0
                    while True:
                        nl = f"{prefix}{r.name}_{k_i}"
                        nr = f"{prefix}{p}_{k_i}"
                        if nl in rname_to_raw_idx and nr in rname_to_raw_idx:
                            il, ir = rname_to_raw_idx[nl], rname_to_raw_idx[nr]
                            avg_row = 0.5 * (A_global[il] + A_global[ir])
                            A_global[il] = avg_row
                            A_global[ir] = avg_row
                            k_i += 1
                        else:
                            break
        # Exact MetaHuman pseudoinverse: M_r2g = (A^T A + eps I)^-1 A^T (BodyShapeEditor.cpp L4862)
        AtA = A_global.T.astype(np.float64) @ A_global.astype(np.float64) + 1e-8 * np.eye(k_g, dtype=np.float64)
        M_r2g = np.linalg.solve(AtA, A_global.T.astype(np.float64)).astype(np.float32)  # (k_g, N_raw)

        # In whitened space, R_centered @ M_r2g.T == sqrt(N) * U[:, :k_g] with exact unit variance (std == 1.0)!
        global_coeffs = (R_centered @ M_r2g.T.astype(np.float64)).astype(np.float32)  # (N, k_g)
        global_stds = np.ones(k_g, dtype=np.float32)

        # Linearized effective global vertex basis for backward-compatible inspection
        X_flat = (verts_all - mean_v[None, :, :]).reshape(N, V * 3)
        GtG = global_coeffs.T.astype(np.float64) @ global_coeffs.astype(np.float64) + 1e-6 * np.eye(k_g)
        global_basis = np.linalg.solve(GtG, global_coeffs.T.astype(np.float64) @ X_flat.astype(np.float64)).T.astype(np.float32)

        # Measure true coupled Hierarchical Global reconstruction RMSE (Skeleton + Soft-Tissue LBS!)
        raw_recon = global_coeffs @ A_global.T  # (N, N_raw)
        jm_full = np.concatenate([regional_joint_bases[r.name] for r in regions if regional_joint_bases[r.name].shape[1] > 0], axis=1) if N_raw_joint > 0 else np.zeros((J * 3, 0), dtype=np.float32)
        sm_full = np.concatenate([regional_bases[r.name] for r in regions if regional_bases[r.name].shape[1] > 0], axis=1) if (N_raw - N_raw_joint) > 0 else np.zeros((V * 3, 0), dtype=np.float32)
        with torch.no_grad():
            t_rec = mean_lt[None, :, :] + (raw_recon[:, :N_raw_joint] @ jm_full.T).reshape(N, J, 3)
            v_s_rec = mean_v_soft[None, :, :] + (raw_recon[:, N_raw_joint:] @ sm_full.T).reshape(N, V, 3)
            b_rec = forward_kinematics(torch.tensor(t_rec, device=self.device), rest_r_t.unsqueeze(0).expand(N, -1, -1), skel.parent_indices)
            v_rec = lbs(torch.tensor(v_s_rec, device=self.device), sw_t, b_rec, inv_bind_mean.unsqueeze(0).expand(N, -1, -1, -1)).cpu().numpy()
            ax = 1 if arch.up_axis.upper() == "Y" else 2
            v_rec[:, :, ax] -= v_rec[:, :, ax].min(axis=1, keepdims=True)
            v_gt_g = verts_all.copy()
            v_gt_g[:, :, ax] -= v_gt_g[:, :, ax].min(axis=1, keepdims=True)
            shape_rmse_mm = float(np.sqrt(np.mean((v_rec - v_gt_g) ** 2)) * 1000.0)

        gui_control_names = [f"global_{i}" for i in range(k_g)] + raw_control_names

        # ------------------------------------------------------------------
        # Stage 2.5: Optional Semantic Regressor (only if dataset provides semantic labels)
        # ------------------------------------------------------------------
        semantic_map: Optional[SemanticRegressor] = None
        common_sem_keys = (
            sorted(set.intersection(*(set(s.semantic_attributes.keys()) for s in dataset.samples)))
            if dataset.samples and all(len(s.semantic_attributes) > 0 for s in dataset.samples)
            else []
        )
        if common_sem_keys:
            sem_samples = {
                k: np.array([s.semantic_attributes[k] for s in dataset.samples], dtype=np.float32)
                for k in common_sem_keys
            }
            semantic_map = SemanticRegressor.fit(sem_samples, global_coeffs, ridge_lambda=1e-2)

            # Fit standardized linear Raw-space weights for MetaHuman Semantic BodyMeasurements (Fat, Masculine/Feminine, Muscularity, or custom!)
            # Standardizing each raw channel before ridge regression ensures small-variance limb/deltoid/bicep/quad channels
            # receive full equal weighting alongside high-vertex torso channels (preventing Fat from hijacking Muscularity!).
            raw_design = R_centered.astype(np.float64)  # (N, N_raw)
            N_raw_tot = raw_design.shape[1]
            if N_raw_tot > 0:
                col_std = np.maximum(np.std(raw_design, axis=0), 1e-4)
                X_std = raw_design / col_std[None, :]
                XtX = X_std.T @ X_std + 6e-2 * N * np.eye(N_raw_tot, dtype=np.float64)
                for m_spec in arch.measurements:
                    if m_spec.kind.lower() != "semantic":
                        continue
                    # Match by exact name, alias, or lowercase key in dataset semantic_attributes
                    cand_keys = [m_spec.name, m_spec.name.lower()]
                    if m_spec.alias:
                        cand_keys.extend([m_spec.alias, m_spec.alias.lower()])
                    matched_key = next((ck for ck in cand_keys if ck in sem_samples), None)
                    if matched_key is not None:
                        y_sem = sem_samples[matched_key].astype(np.float64)
                        y_bias = float(np.mean(y_sem))
                        w_std = np.linalg.solve(XtX, X_std.T @ (y_sem - y_bias))
                        w_sem = (w_std / col_std).astype(np.float32)
                        m_spec.semantic_weights = w_sem.tolist()
                        m_spec.semantic_bias = y_bias

        # ------------------------------------------------------------------
        # Stage 3: Adaptive Skinning SparseMatrixPCA (driven strictly by global_hat!)
        # ------------------------------------------------------------------
        skin_pca: Optional[SparseMatrixPCA] = None
        skin_samples = self._gather_or_optimize_skin_weights(dataset, joints_all)
        if self.cfg.train_skin_pca and skin_samples is not None:
            max_var = float(np.max(np.abs(skin_samples - skin_samples[0:1])))
            if max_var > 1e-6:
                rows_per_part = [r.vertex_indices.tolist() for r in arch.regions] if arch.regions else None
                if rows_per_part is not None:
                    assigned = {v for part in rows_per_part for v in part}
                    rem = [v for v in range(V) if v not in assigned]
                    if rem:
                        rows_per_part.append(rem)
                skin_pca = SparseMatrixPCA.fit(
                    skin_samples,
                    global_coeffs,
                    rows_per_part=rows_per_part,
                    support_threshold=1e-4,
                    max_modes_per_part=4,
                    variance_ratio=0.98,
                )

        # ------------------------------------------------------------------
        # Stage 4: Adaptive RBF Corrective SparseMatrixPCA (driven strictly by global_hat!)
        # ------------------------------------------------------------------
        rbf_pca: Optional[SparseMatrixPCA] = None
        rbf_before_mm = 0.0
        rbf_after_mm = 0.0
        if (
            self.cfg.train_rbf_pca
            and arch.rig_schema is not None
            and arch.rig_schema.num_rbf_controls > 0
            and any(len(s.pose_frames) > 0 for s in dataset.samples)
        ):
            rbf_mats, rbf_before_mm, rbf_after_mm = self._optimize_per_identity_rbf(
                dataset, joints_all, skin_samples
            )
            # BUG FIX #1: Fit rbf_pca ONLY on identities that actually have ROM pose_frames!
            # Including zero-filled non-ROM samples diluted RBF amplitude by rom_count/N (~8x loss)!
            rom_mask = np.array([len(s.pose_frames) > 0 for s in dataset.samples], dtype=bool)
            rbf_sub = rbf_mats[rom_mask]
            g_sub = global_coeffs[rom_mask]
            if rbf_sub.shape[0] >= 2 and float(np.max(np.abs(rbf_sub))) > 1e-6:
                rbf_pca = SparseMatrixPCA.fit(
                    rbf_sub,
                    g_sub,
                    rows_per_part=None,
                    support_threshold=1e-5,
                    max_modes_per_part=min(8, rbf_sub.shape[0] - 1, k_g),
                )

        model = BodyModel(
            archetype=arch,
            mean_vertices=mean_v_soft,
            global_vertex_basis=global_basis,
            regional_vertex_bases=regional_bases,
            joint_estimator=joint_estimator,
            skin_pca=skin_pca,
            rbf_pca=rbf_pca,
            semantic_map=semantic_map,
            global_stds=global_stds,
            regional_stds=regional_stds,
            mean_local_translations=mean_lt,
            regional_joint_bases=regional_joint_bases,
            regional_joint_stds=regional_joint_stds,
            region_to_joints=region_to_joints,
            gui_to_raw_global=A_global,
            raw_to_global_solve=M_r2g,
            raw_control_names=raw_control_names,
            gui_control_names=gui_control_names,
        )

        reg_counts = {k: v.shape[1] for k, v in regional_bases.items()}
        reg_j_counts = {k: v.shape[1] for k, v in regional_joint_bases.items()}
        metrics = BodyTrainMetrics(
            num_identities=N,
            num_global_modes=k_g,
            num_semantic_controls=len(semantic_map.semantic_names) if semantic_map else 0,
            regional_mode_counts=reg_counts,
            regional_joint_mode_counts=reg_j_counts,
            total_shape_dimensions=sum(reg_counts.values()),
            total_skeleton_dimensions=sum(reg_j_counts.values()),
            joint_estimator_rmse_mm=je_rmse_mm,
            skeleton_pca_rmse_mm=skel_pca_rmse_mm,
            shape_recon_rmse_mm=shape_rmse_mm,
            skin_pca_modes=skin_pca.total_modes if skin_pca else 0,
            rbf_pca_modes=rbf_pca.total_modes if rbf_pca else 0,
            rbf_pose_rmse_before_mm=rbf_before_mm,
            rbf_pose_rmse_after_mm=rbf_after_mm,
        )
        return model, metrics

    def _gather_or_optimize_skin_weights(
        self,
        dataset: BodyDataset,
        joints_all: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Collect per-identity GT skinning weights or refine them via differentiable LBS on ROM poses."""
        arch = dataset.archetype
        if all(s.skin_weights is not None for s in dataset.samples):
            first = dataset.samples[0].skin_weights
            if not all(s.skin_weights is first for s in dataset.samples):
                return np.stack([s.skin_weights for s in dataset.samples], axis=0).astype(np.float32)

        if arch.default_skin_weights is None:
            return None

        skel = arch.skeleton
        N = dataset.num_samples
        V = arch.num_vertices
        J = skel.num_joints
        base_sw = arch.default_skin_weights.astype(np.float32)

        # If no per-identity GT skinning and no ROM poses, optionally derive anatomically-adapted
        # per-identity skinning weights by re-weighting each vertex's active bone support according
        # to inverse squared bone-segment distance on that body's true geometry & skeleton!
        has_rom = any(len(s.pose_frames) > 0 for s in dataset.samples)
        if not has_rom and self.cfg.synthesize_geometric_skin_variation:
            # Precompute active bone list per vertex from archetype support (sparse!)
            arch_bind = forward_kinematics(
                torch.tensor(skel.rest_local_translations),
                torch.tensor(skel.rest_local_rotations_xyz),
                skel.parent_indices,
            ).numpy()
            arch_wj = arch_bind[:, :3, 3]
            nz_v, nz_j = np.nonzero(base_sw > 1e-4)
            # Distance of each (v, j) pair on archetype vs sample i -> smooth geometric modulation
            arch_d = np.linalg.norm(arch.vertices[nz_v] - arch_wj[nz_j], axis=1) + 0.03
            out_sw = np.zeros((N, V, J), dtype=np.float32)
            for i, s in enumerate(dataset.samples):
                d_i = np.linalg.norm(s.neutral_vertices[nz_v] - joints_all[i][nz_j], axis=1) + 0.03
                # Closer bone gains weight smoothly; far bone attenuates
                ratio = np.clip((arch_d / d_i) ** 1.2, 0.5, 2.0)
                w_mat = np.zeros((V, J), dtype=np.float32)
                w_mat[nz_v, nz_j] = base_sw[nz_v, nz_j] * ratio
                rs = w_mat.sum(axis=1, keepdims=True)
                out_sw[i] = np.where(rs > 1e-8, w_mat / np.maximum(rs, 1e-8), base_sw)
            return out_sw

        if not has_rom:
            return None
        support_mask = (base_sw > 1e-4).astype(np.float32)
        out_sw = np.repeat(base_sw[None, :, :], N, axis=0)

        for i, sample in enumerate(dataset.samples):
            if not sample.pose_frames:
                continue
            j_i = joints_all[i]
            R_rest_w_s = forward_kinematics(
                torch.tensor(skel.rest_local_translations, dtype=torch.float32),
                torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32),
                skel.parent_indices,
            )[:, :3, :3].numpy().astype(np.float32)
            loc_t = np.array(
                [j_i[j] if p < 0 else (R_rest_w_s[p].T @ (j_i[j] - j_i[p])) for j, p in enumerate(skel.parent_indices)],
                dtype=np.float32,
            )
            loc_t_t = torch.tensor(loc_t, dtype=torch.float32, device=self.device)
            loc_r_t = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32, device=self.device)
            _, inv_bind = compute_bind_matrices(loc_t_t, loc_r_t, skel.parent_indices)
            v_t = torch.tensor(sample.neutral_vertices, dtype=torch.float32, device=self.device)

            # Optimize logits masked to active support
            init_w = torch.tensor(np.maximum(base_sw, 1e-6), dtype=torch.float32, device=self.device)
            mask_t = torch.tensor(support_mask, dtype=torch.float32, device=self.device)
            logits = torch.log(init_w).detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([logits], lr=0.05)

            pose_rots = torch.tensor(
                np.stack([p[0] for p in sample.pose_frames], axis=0), dtype=torch.float32, device=self.device
            )
            pose_gt = torch.tensor(
                np.stack([p[1] for p in sample.pose_frames], axis=0), dtype=torch.float32, device=self.device
            )
            wm_batch = forward_kinematics(
                loc_t_t.unsqueeze(0).expand(len(sample.pose_frames), -1, -1),
                loc_r_t.unsqueeze(0).expand(len(sample.pose_frames), -1, -1),
                skel.parent_indices,
                pose_rotations_xyz=pose_rots,
            )

            for _ in range(self.cfg.skin_opt_steps):
                opt.zero_grad()
                exp_l = torch.exp(logits - logits.max(dim=-1, keepdim=True).values) * mask_t
                w_cur = exp_l / torch.clamp(exp_l.sum(dim=-1, keepdim=True), min=1e-8)
                pred = lbs(v_t.unsqueeze(0).expand(len(sample.pose_frames), -1, -1), w_cur, wm_batch, inv_bind.unsqueeze(0))
                loss = torch.mean((pred - pose_gt) ** 2) + 1e-3 * torch.mean((w_cur - init_w) ** 2)
                loss.backward()
                opt.step()

            with torch.no_grad():
                exp_l = torch.exp(logits - logits.max(dim=-1, keepdim=True).values) * mask_t
                w_cur = exp_l / torch.clamp(exp_l.sum(dim=-1, keepdim=True), min=1e-8)
                out_sw[i] = w_cur.cpu().numpy()

        return out_sw

    def _optimize_per_identity_rbf(
        self,
        dataset: BodyDataset,
        joints_all: np.ndarray,
        skin_samples: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, float, float]:
        """Solve per-identity RBF corrective joint matrix via differentiable DiffRBF + DiffLBS."""
        arch = dataset.archetype
        skel = arch.skeleton
        schema = arch.rig_schema
        N = dataset.num_samples
        J = skel.num_joints
        dof = schema.dof_per_joint
        n_rbf = schema.num_rbf_controls

        rbf_layer = RBFLogicLayer(schema.rbf_solvers).to(self.device)
        ts_layer = TwistSwingLayer(schema.twist_swings).to(self.device)

        # Restrict each RBF solver column STRICTLY to anatomically local corrective/helper/twist joints!
        # Prevents cross-body leakage (e.g. left arm raise NEVER touches right chest or left thigh!)
        driver_joints = {dj for solver in schema.rbf_solvers for dj in solver.driver_joint_indices}
        bd_aux_joints = {
            idx for idx, jn in enumerate(skel.joint_names)
            if skel.is_bd_corrective(idx) or any(k in jn.lower() for k in ("clavicle", "_helper", "_corr"))
        }
        active_corr_joints = (
            set(skel.surface_joint_vertex_map.keys()) | set(skel.dependent_joint_indices) | bd_aux_joints
        ) - driver_joints
        if not active_corr_joints:
            active_corr_joints = {j for j in range(J) if j not in driver_joints}

        mean_j = joints_all.mean(axis=0)  # (J, 3)
        jnames = skel.joint_names

        def _joint_side(jn: str) -> str:
            jl = jn.lower()
            if jl.startswith("l_") or jl.endswith(".l") or jl.endswith("_l"):
                return "L"
            if jl.startswith("r_") or jl.endswith(".r") or jl.endswith("_r"):
                return "R"
            return "C"

        corr_mask = torch.zeros((J * dof, n_rbf), dtype=torch.float32, device=self.device)
        for solver in schema.rbf_solvers:
            drv_pos = np.mean([mean_j[dj] for dj in solver.driver_joint_indices], axis=0)
            drv_sides = {_joint_side(jnames[dj]) for dj in solver.driver_joint_indices} - {"C"}
            drv_side = next(iter(drv_sides)) if len(drv_sides) == 1 else "C"
            local_corrs = []
            for j in active_corr_joints:
                js = _joint_side(jnames[j])
                if drv_side != "C" and js != "C" and js != drv_side:
                    continue
                if float(np.linalg.norm(mean_j[j] - drv_pos)) <= 0.36:
                    local_corrs.append(j)
            if not local_corrs:
                cands = [j for j in active_corr_joints if drv_side == "C" or _joint_side(jnames[j]) in ("C", drv_side)]
                cands.sort(key=lambda j: float(np.linalg.norm(mean_j[j] - drv_pos)))
                local_corrs = cands[:4]

            # BUG FIX #2: Rest pose columns MUST be strictly 0 so neutral pose has ZERO RBF distortion!
            for pname, c_idx in zip(solver.pose_names, solver.pose_control_indices):
                if pname.lower() not in ("rest", "neutral", "default") and 0 <= c_idx < n_rbf:
                    for j in local_corrs:
                        corr_mask[j * dof : (j + 1) * dof, c_idx] = 1.0

        # Physical per-DOF bounds & active-entry regularization so helper/twist bones stay smooth & kink-free
        dof_bound = torch.zeros((J * dof, 1), dtype=torch.float32, device=self.device)
        dof_reg = torch.zeros((J * dof, 1), dtype=torch.float32, device=self.device)
        for j in range(J):
            dof_bound[j * dof : j * dof + 3, 0] = 0.030      # ±3.0 cm corrective helper translation cap
            dof_bound[j * dof + 3 : (j + 1) * dof, 0] = 0.35  # ±20 deg corrective helper rotation cap
            dof_reg[j * dof : j * dof + 3, 0] = 2.0e-3
            dof_reg[j * dof + 3 : (j + 1) * dof, 0] = 5.0e-4
        n_active_mask = float(torch.clamp(corr_mask.sum(), min=1.0).item())

        rbf_mats = np.zeros((N, J * dof, n_rbf), dtype=np.float32)
        err_before_list = []
        err_after_list = []

        R_rest_w_rbf = forward_kinematics(
            torch.tensor(skel.rest_local_translations, dtype=torch.float32),
            torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32),
            skel.parent_indices,
        )[:, :3, :3].numpy().astype(np.float32)

        for i, sample in enumerate(dataset.samples):
            if not sample.pose_frames:
                continue
            P = len(sample.pose_frames)
            j_i = joints_all[i]
            loc_t = np.array(
                [j_i[j] if p < 0 else (R_rest_w_rbf[p].T @ (j_i[j] - j_i[p])) for j, p in enumerate(skel.parent_indices)],
                dtype=np.float32,
            )
            loc_t_t = torch.tensor(loc_t, dtype=torch.float32, device=self.device)
            loc_r_t = torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32, device=self.device)
            _, inv_bind = compute_bind_matrices(loc_t_t, loc_r_t, skel.parent_indices)

            v_t = torch.tensor(sample.neutral_vertices, dtype=torch.float32, device=self.device)
            sw_np = skin_samples[i] if skin_samples is not None else arch.default_skin_weights
            sw_t = torch.tensor(sw_np, dtype=torch.float32, device=self.device)

            pose_rots = torch.tensor(
                np.stack([p[0] for p in sample.pose_frames], axis=0), dtype=torch.float32, device=self.device
            )  # (P, J, 3)
            pose_gt = torch.tensor(
                np.stack([p[1] for p in sample.pose_frames], axis=0), dtype=torch.float32, device=self.device
            )  # (P, V, 3)
            rbf_acts = rbf_layer(pose_rots).detach()  # (P, n_rbf)

            # Baseline error before RBF correction
            with torch.no_grad():
                dr0 = ts_layer(pose_rots)
                wm0 = forward_kinematics(
                    loc_t_t.unsqueeze(0).expand(P, -1, -1),
                    loc_r_t.unsqueeze(0).expand(P, -1, -1),
                    skel.parent_indices,
                    pose_rotations_xyz=dr0,
                )
                pred0 = lbs(v_t.unsqueeze(0).expand(P, -1, -1), sw_t, wm0, inv_bind.unsqueeze(0))
                err_before_list.append(float(torch.sqrt(torch.mean((pred0 - pose_gt) ** 2)).item() * 1000.0))

            mat_param = torch.zeros((J * dof, n_rbf), dtype=torch.float32, device=self.device, requires_grad=True)
            opt = torch.optim.Adam([mat_param], lr=self.cfg.rbf_lr)
            for _ in range(self.cfg.rbf_opt_steps):
                opt.zero_grad()
                M_eff = torch.clamp(mat_param, -dof_bound, dof_bound) * corr_mask
                deltas = torch.matmul(rbf_acts, M_eff.T).reshape(P, J, dof)
                dt = deltas[..., :3]
                dr = ts_layer(pose_rots + deltas[..., 3:6])
                wm = forward_kinematics(
                    loc_t_t.unsqueeze(0) + dt,
                    loc_r_t.unsqueeze(0).expand(P, -1, -1),
                    skel.parent_indices,
                    pose_rotations_xyz=dr,
                )
                pred = lbs(v_t.unsqueeze(0).expand(P, -1, -1), sw_t, wm, inv_bind.unsqueeze(0))
                reg_loss = torch.sum(dof_reg * (M_eff ** 2)) / n_active_mask
                loss = torch.mean((pred - pose_gt) ** 2) + reg_loss
                loss.backward()
                opt.step()

            with torch.no_grad():
                M_eff = torch.clamp(mat_param, -dof_bound, dof_bound) * corr_mask
                deltas = torch.matmul(rbf_acts, M_eff.T).reshape(P, J, dof)
                wm = forward_kinematics(
                    loc_t_t.unsqueeze(0) + deltas[..., :3],
                    loc_r_t.unsqueeze(0).expand(P, -1, -1),
                    skel.parent_indices,
                    pose_rotations_xyz=ts_layer(pose_rots + deltas[..., 3:6]),
                )
                pred = lbs(v_t.unsqueeze(0).expand(P, -1, -1), sw_t, wm, inv_bind.unsqueeze(0))
                err_after_list.append(float(torch.sqrt(torch.mean((pred - pose_gt) ** 2)).item() * 1000.0))
                rbf_mats[i] = M_eff.cpu().numpy()

        before_mm = float(np.mean(err_before_list)) if err_before_list else 0.0
        after_mm = float(np.mean(err_after_list)) if err_after_list else 0.0
        return rbf_mats, before_mm, after_mm
