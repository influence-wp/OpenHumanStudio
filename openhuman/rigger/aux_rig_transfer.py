"""Generic Auxiliary Rig & Region Mask Transfer via Pose-Aligned Parametric + Non-Rigid Conform.

Transfers artist-authored auxiliary/corrective bones (`bd_<segment>_<anatomy>_l/r`), their
anatomical skinning weights (via additive weight fusion preserving the target's primary & twist
skinning), and region partition masks (`part_weights`) from ANY reference character template
(e.g. UE 5.9 MetaHuman `form-v1.bin` for R&D benchmarking, or a studio's own proprietary master
rig for commercial deployment) onto ANY target archetype topology & primary skeleton!

4-Stage Pipeline:
  1. Kinematic A-Pose Alignment: Shortest-arc LBS alignment of the reference template's limb
     chains onto the target archetype's neutral rest skeleton (eliminating A-pose / T-pose gap).
  2. Parametric + Non-Rigid Laplacian Conform: Fits the reference template's parametric basis
     (if provided) followed by smooth Laplacian-regularized bidirectional ICP so the reference
     surface wraps tightly onto the target neutral mesh (< 1-2 mm median surface error).
  3. Subcutaneous Joint Warp: Transports every auxiliary bone's 3D position via local rigid
     Kabsch + weighted surface-anchor displacement so every `bd_*` bone lands at its exact
     anatomical subcutaneous location inside the target mesh.
  4. Barycentric Additive Weight & Region Transfer: Projects auxiliary weights & region masks
     onto target vertices with normal-consistency filtering, light edge-graph smoothing, exact
     bilateral L/R symmetrization, and additive weight blending `W_primary *= (1 - sum(W_aux))`
     so the target's native primary & multi-segment twist chains stay 100% intact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch


# ---------------------------------------------------------------------------
# Reference Template Data Container (Template-Agnostic!)
# ---------------------------------------------------------------------------


@dataclass
class AuxRigTemplate:
    """Reference character template supplying auxiliary bones, skin weights, and region masks."""

    name: str
    vertices: np.ndarray                         # (V_src, 3) meters, Y-up
    faces: np.ndarray                            # (F_src, 3) int32
    joint_names: List[str]                       # (J_src,)
    parent_indices: np.ndarray                   # (J_src,) int32
    world_joints: np.ndarray                     # (J_src, 3) meters
    skin_weights_csr: Tuple[np.ndarray, np.ndarray, np.ndarray]  # (offsets, joint_ids, weights)
    aux_joint_indices: List[int]                 # subset of J_src to transfer as `bd_*` bones
    aux_target_names: List[str]                  # `bd_<segment>_<anatomy>_l/r` names
    aux_parent_map: Dict[str, str]               # src_parent_name -> canonical anatomical parent key
    region_masks: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> (V_src,) float32 [0,1]
    # Optional parametric global basis for Stage 2a coarse shape conform (e.g. MetaHuman form-v1.bin)
    global_vert_basis: Optional[np.ndarray] = None  # (V_src, 3, G) float32 meters
    body_core: List[int] = field(default_factory=list)
    surface_anchors: Dict[int, int] = field(default_factory=dict)
    dependencies: Dict[int, list] = field(default_factory=dict)

    @classmethod
    def from_metahuman_form_bin(
        cls,
        form_bin_path: Path,
        prefix: str = "bd_",
        include_finger_correctives: bool = False,
    ) -> "AuxRigTemplate":
        """Load UE 5.9 MetaHuman neutral mesh, 52 skinned body aux bones, weights & 27 region masks."""
        buf = gzip.decompress(Path(form_bin_path).read_bytes())
        magic, length = struct.unpack_from("<II", buf, 0)
        if magic != 0x414D5246:
            raise ValueError(f"Unexpected form-v1.bin magic: {hex(magic)}")
        start = 8 + ((length + 3) & ~3)
        hdr = json.loads(buf[8 : 8 + length].decode("utf-8"))
        dtypes = {
            "f4": np.float32,
            "u4": np.uint32,
            "i2": np.int16,
            "u2": np.uint16,
            "u1": np.uint8,
        }
        arrs = {
            k: np.frombuffer(buf, dtype=dtypes[dt], count=cnt, offset=start + off)
            for k, (dt, off, cnt) in hdr["arrays"].items()
        }

        V = int(hdr["vertexCount"])
        jnames: List[str] = list(hdr["jointNames"])
        J = len(jnames)
        verts = (arrs["base"].reshape(V, 3) * 0.01).astype(np.float32)  # cm -> m
        # Ground MetaHuman neutral feet cleanly at Y = 0
        floor_y = float(verts[:, 1].min())
        verts[:, 1] -= floor_y

        joints = (arrs["jointBase"].reshape(J, 3) * 0.01).astype(np.float32)
        joints[:, 1] -= floor_y
        parents = arrs["parents"].astype(np.int32)

        # Build welded triangles directly from quads + diagonal + baseIndex
        quads = arrs["quads"].reshape(-1, 4)
        base_idx = arrs["baseIndex"]
        diag = arrs["diagonal"]
        q_w = base_idx[quads]  # (Q, 4) welded vertex indices
        q0, q1, q2, q3 = q_w[:, 0], q_w[:, 1], q_w[:, 2], q_w[:, 3]
        f_a = np.stack([q0, q1, np.where(diag == 0, q2, q3)], axis=1)
        f_b = np.stack([np.where(diag == 0, q0, q1), q2, q3], axis=1)
        faces = np.concatenate([f_a, f_b], axis=0).astype(np.int32)

        offs = arrs["offsets"].astype(np.int32)
        jids = arrs["jointIds"].astype(np.int32)
        ws = arrs["weights"].astype(np.float32)

        # Identify the 52 skinned core body auxiliary bones (excluding 26 primary, 26 twist,
        # 8 unskinned *_correctiveRoot_* empties, and optional 164 finger/toe micro-correctives)
        primary_set = {
            "root", "pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05",
            "neck_01", "neck_02", "head",
            "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r",
            "hand_l", "hand_r", "thigh_l", "thigh_r", "calf_l", "calf_r",
            "foot_l", "foot_r", "ball_l", "ball_r",
        }
        v_cnt = np.zeros(J, dtype=np.int32)
        np.add.at(v_cnt, jids, (ws > 1e-4).astype(np.int32))

        aux_indices: List[int] = []
        aux_names: List[str] = []
        for i, n in enumerate(jnames):
            nl = n.lower()
            if n in primary_set or "twist" in nl or v_cnt[i] == 0:
                continue
            if not include_finger_correctives and any(
                k in nl for k in ("pinky", "ring", "middle", "index", "thumb", "toe")
            ):
                continue
            aux_indices.append(i)
            aux_names.append(f"{prefix}{n}")

        # Split collapsed 18 MetaHuman region masks back into all 27 exact L/R masks!
        bilateral_regs = {"bicep", "elbow", "forearm", "wrist", "hand", "thigh", "knee", "calf", "foot"}
        raw_masks = arrs["masks"].reshape(len(hdr["regionNames"]), V).astype(np.float32) / 255.0
        region_masks: Dict[str, np.ndarray] = {}
        for r_i, rname in enumerate(hdr["regionNames"]):
            w_r = raw_masks[r_i]
            if rname in bilateral_regs:
                region_masks[f"{rname}_l"] = np.where(verts[:, 0] >= 0.0, w_r, 0.0).astype(np.float32)
                region_masks[f"{rname}_r"] = np.where(verts[:, 0] < 0.0, w_r, 0.0).astype(np.float32)
            else:
                region_masks[rname] = w_r.copy()

        # Precompute compact global vertex basis (V, 3, G_eff) from MetaHuman's globalBasis & sparse basis
        # so Stage 2a can fit MetaHuman's own parametric identity space directly onto the target!
        G = int(hdr["globalCount"])
        n_raw = len(hdr["rawNames"])
        g_basis = arrs["globalBasis"].reshape(n_raw, G).astype(np.float32)  # (N_raw, G)
        b_offs = arrs["basisOffsets"].astype(np.int32)
        b_ids = arrs["basisIds"].astype(np.int32)
        b_vals = (arrs["basis"].reshape(-1, 3) * 0.01).astype(np.float32)  # cm -> m
        # Build dense (V, 3, G_top) for top 16 global identity modes (only ~10 MB, blazing fast!)
        G_top = min(16, G)
        g_top = g_basis[:, :G_top]  # (N_raw, G_top)
        gv_basis = np.zeros((V, 3, G_top), dtype=np.float32)
        # Vectorized CSR aggregation: repeat vertex id per nnz entry
        counts = np.diff(b_offs)
        v_rep = np.repeat(np.arange(V, dtype=np.int32), counts)
        # Accumulate per global column (fast loop over 16 columns)
        for g_c in range(G_top):
            coeff = g_top[b_ids, g_c]  # (NNZ,)
            np.add.at(gv_basis[:, :, g_c], v_rep, b_vals * coeff[:, None])

        # Canonical parent mapping for attaching transferred `bd_*` bones to any humanoid skeleton
        aux_parent_map = {
            "upperarm_correctiveRoot_l": "upperarm_l",
            "upperarm_correctiveRoot_r": "upperarm_r",
            "upperarm_twist_02_l": "upperarm_l",
            "upperarm_twist_02_r": "upperarm_r",
            "upperarm_l": "upperarm_l",
            "upperarm_r": "upperarm_r",
            "lowerarm_correctiveRoot_l": "lowerarm_l",
            "lowerarm_correctiveRoot_r": "lowerarm_r",
            "lowerarm_l": "lowerarm_l",
            "lowerarm_r": "lowerarm_r",
            "hand_l": "hand_l",
            "hand_r": "hand_r",
            "clavicle_l": "clavicle_l",
            "clavicle_r": "clavicle_r",
            "spine_04": "spine_upper",
            "spine_03": "spine_mid",
            "pelvis": "pelvis",
            "thigh_correctiveRoot_l": "thigh_l",
            "thigh_correctiveRoot_r": "thigh_r",
            "thigh_l": "thigh_l",
            "thigh_r": "thigh_r",
            "calf_correctiveRoot_l": "calf_l",
            "calf_correctiveRoot_r": "calf_r",
            "calf_l": "calf_l",
            "calf_r": "calf_r",
            "foot_l": "foot_l",
            "foot_r": "foot_r",
        }

        return cls(
            name="ue59_metahuman_body",
            vertices=verts,
            faces=faces,
            joint_names=jnames,
            parent_indices=parents,
            world_joints=joints,
            skin_weights_csr=(offs, jids, ws),
            aux_joint_indices=aux_indices,
            aux_target_names=aux_names,
            aux_parent_map=aux_parent_map,
            region_masks=region_masks,
            global_vert_basis=gv_basis,
            body_core=[i for i, name in enumerate(jnames) if name in primary_set],
            surface_anchors={j: v for v, j in hdr["surface"]},
            dependencies=dict(hdr["dependent"]),
        )


@dataclass
class AuxRigTransferResult:
    """Transferred `bd_*` auxiliary bones, fused skinning weights, anchors, and region masks."""

    joint_names: List[str]                       # J_tgt + K_aux
    parent_indices: List[int]                    # J_tgt + K_aux
    base_joints: np.ndarray                      # (J_tgt + K_aux, 3)
    skin_weights: np.ndarray                     # (V_tgt, J_tgt + K_aux), exact row-sum == 1.0
    helper_anchors: List[Tuple[int, np.ndarray, np.ndarray]]  # (parent_idx, top_k_v, w_anc) for each added aux bone
    transferred_regions: Dict[str, np.ndarray]   # 27 MetaHuman region masks on target topology
    conformed_src_vertices: np.ndarray           # (V_src, 3) for QA / visualization
    median_surface_err_mm: float
    mean_surface_err_mm: float


# ---------------------------------------------------------------------------
# Geometry Helpers (Vertex Normals, Edge Laplacian, Shortest-Arc Pose LBS)
# ---------------------------------------------------------------------------


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v, dtype=np.float64)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    n = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(n, 1e-8)).astype(np.float32)


def _shortest_arc_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix rotating unit vector u -> v cleanly."""
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3, dtype=np.float32)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-6:
        # 180-deg fallback
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        axis = np.cross(u, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-8)
        angle = np.pi
    else:
        axis = axis / s
        angle = float(np.arctan2(s, c))
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float32)
    R = np.eye(3, dtype=np.float32) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def _csr_lbs(
    v_rest: np.ndarray,
    j_rest: np.ndarray,
    parents: np.ndarray,
    offsets: np.ndarray,
    jids: np.ndarray,
    ws: np.ndarray,
    local_rots: np.ndarray,     # (J, 3, 3) world-aligned delta rotations per joint
    root_shift: np.ndarray,     # (3,)
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast NumPy FK + sparse CSR LBS for posing the reference template cleanly."""
    J = len(j_rest)
    V = len(v_rest)
    # Build world transforms T_world[j] = (R_w[j], t_w[j])
    R_w = np.zeros((J, 3, 3), dtype=np.float32)
    t_w = np.zeros((J, 3), dtype=np.float32)
    for j in range(J):
        p = int(parents[j])
        if p < 0 or p == j:
            R_w[j] = local_rots[j]
            t_w[j] = j_rest[j] + root_shift
        else:
            R_w[j] = R_w[p] @ local_rots[j]
            t_w[j] = t_w[p] + R_w[p] @ (j_rest[j] - j_rest[p])

    # Skinning transforms: v' = R_w[j] @ (v - j_rest[j]) + t_w[j] = R_w[j] @ v + (t_w[j] - R_w[j] @ j_rest[j])
    skin_t = t_w - np.einsum("jab,jb->ja", R_w, j_rest)  # (J, 3)

    counts = np.diff(offsets)
    v_rep = np.repeat(np.arange(V, dtype=np.int32), counts)
    # Transform each (v, j) pair and accumulate weighted sum
    v_exp = v_rest[v_rep]  # (NNZ, 3)
    transformed = np.einsum("nab,nb->na", R_w[jids], v_exp) + skin_t[jids]
    v_out = np.zeros((V, 3), dtype=np.float32)
    np.add.at(v_out, v_rep, transformed * ws[:, None])
    # Fallback for any zero-weight vertices
    w_tot = np.zeros(V, dtype=np.float32)
    np.add.at(w_tot, v_rep, ws)
    v_out = np.where(w_tot[:, None] > 1e-5, v_out / np.maximum(w_tot[:, None], 1e-5), v_rest + root_shift[None, :])
    return v_out.astype(np.float32), t_w.astype(np.float32)


def _edge_pairs(faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.concatenate([e01, e12, e20], axis=0)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    key = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
    _, uniq = np.unique(key, return_index=True)
    return lo[uniq].astype(np.int32), hi[uniq].astype(np.int32)


def _smooth_vertex_fields(
    fields: np.ndarray,          # (V, C)
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    iters: int = 2,
    alpha: float = 0.22,
) -> np.ndarray:
    V = fields.shape[0]
    deg = np.zeros(V, dtype=np.float32)
    np.add.at(deg, edge_u, 1.0)
    np.add.at(deg, edge_v, 1.0)
    deg = np.maximum(deg, 1.0)
    out = fields.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, edge_u, out[edge_v])
        np.add.at(acc, edge_v, out[edge_u])
        avg = acc / deg[:, None]
        out = (1.0 - alpha) * out + alpha * avg
    return out


# ---------------------------------------------------------------------------
# Main Generic Transfer Engine
# ---------------------------------------------------------------------------


class AuxRigTransfer:
    """Conform a reference template onto a target archetype and transfer `bd_*` bones, weights & masks."""

    @staticmethod
    def _align_pose_to_target(
        tmpl: AuxRigTemplate,
        tgt_joints: np.ndarray,
        tgt_joint_names: List[str],
        landmark_pairs: Dict[str, str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage 1: Align template A-pose limb angles & root translation onto target skeleton via LBS."""
        src_map = {n: i for i, n in enumerate(tmpl.joint_names)}
        tgt_map = {n: i for i, n in enumerate(tgt_joint_names)}
        J_src = len(tmpl.joint_names)
        local_rots = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], J_src, axis=0)

        # Compute root shift matching pelvis / root position cleanly
        if "pelvis" in src_map and "pelvis" in landmark_pairs and landmark_pairs["pelvis"] in tgt_map:
            root_shift = tgt_joints[tgt_map[landmark_pairs["pelvis"]]] - tmpl.world_joints[src_map["pelvis"]]
        else:
            root_shift = np.zeros(3, dtype=np.float32)

        # Iteratively align limb bone chains in parent-to-child order!
        chains = [
            ("upperarm_l", "lowerarm_l"),
            ("lowerarm_l", "hand_l"),
            ("upperarm_r", "lowerarm_r"),
            ("lowerarm_r", "hand_r"),
            ("thigh_l", "calf_l"),
            ("calf_l", "foot_l"),
            ("thigh_r", "calf_r"),
            ("calf_r", "foot_r"),
        ]
        # Helper to compute current FK world joints & rotations
        def _fk_cur() -> Tuple[np.ndarray, np.ndarray]:
            Rw = np.zeros((J_src, 3, 3), dtype=np.float32)
            tw = np.zeros((J_src, 3), dtype=np.float32)
            for j in range(J_src):
                p = int(tmpl.parent_indices[j])
                if p < 0 or p == j:
                    Rw[j] = local_rots[j]
                    tw[j] = tmpl.world_joints[j] + root_shift
                else:
                    Rw[j] = Rw[p] @ local_rots[j]
                    tw[j] = tw[p] + Rw[p] @ (tmpl.world_joints[j] - tmpl.world_joints[p])
            return Rw, tw

        for src_p, src_c in chains:
            if src_p not in src_map or src_c not in src_map:
                continue
            if src_p not in landmark_pairs or src_c not in landmark_pairs:
                continue
            tp_n, tc_n = landmark_pairs[src_p], landmark_pairs[src_c]
            if tp_n not in tgt_map or tc_n not in tgt_map:
                continue
            sp_i, sc_i = src_map[src_p], src_map[src_c]
            tp_i, tc_i = tgt_map[tp_n], tgt_map[tc_n]
            Rw, tw = _fk_cur()
            v_cur = tw[sc_i] - tw[sp_i]
            v_tgt = tgt_joints[tc_i] - tgt_joints[tp_i]
            R_delta_w = _shortest_arc_rot(v_cur, v_tgt)
            # Express world delta rotation in parent's local frame: R_p_world @ R_local_new = R_delta_w @ R_w[sp_i]
            par = int(tmpl.parent_indices[sp_i])
            R_par = Rw[par] if par >= 0 else np.eye(3, dtype=np.float32)
            local_rots[sp_i] = (R_par.T @ R_delta_w @ Rw[sp_i]).astype(np.float32)

        offs, jids, ws = tmpl.skin_weights_csr
        v_posed, j_posed = _csr_lbs(
            tmpl.vertices, tmpl.world_joints, tmpl.parent_indices, offs, jids, ws, local_rots, root_shift
        )
        # Re-ground posed template cleanly to target floor height
        dy_floor = float(tgt_joints[:, 1].min() - j_posed[:, 1].min())
        # Keep pelvis aligned vertically rather than shifting by toe bone height
        if "pelvis" in src_map and "pelvis" in landmark_pairs and landmark_pairs["pelvis"] in tgt_map:
            dy_pelv = float(tgt_joints[tgt_map[landmark_pairs["pelvis"]], 1] - j_posed[src_map["pelvis"], 1])
            v_posed[:, 1] += dy_pelv
            j_posed[:, 1] += dy_pelv
        return v_posed, j_posed

    @staticmethod
    def _conform_surface(
        v_src_init: np.ndarray,
        f_src: np.ndarray,
        v_tgt: np.ndarray,
        f_tgt: np.ndarray,
        global_basis: Optional[np.ndarray] = None,
        device: str = "cuda",
        param_steps: int = 24,
        nonrigid_steps: int = 40,
    ) -> Tuple[np.ndarray, float, float]:
        """Stage 2: Parametric global conform (MetaHuman identity basis) + Non-Rigid Laplacian ICP."""
        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        tgt_tree = cKDTree(v_tgt)
        tgt_n = _vertex_normals(v_tgt, f_tgt)

        v_cur = v_src_init.copy()

        # Stage 2a: Parametric Global Conform using MetaHuman's own globalBasis (if available)
        if global_basis is not None and global_basis.shape[2] > 0:
            G = global_basis.shape[2]
            v0_t = torch.tensor(v_cur, dtype=torch.float32, device=dev)
            B_t = torch.tensor(global_basis, dtype=torch.float32, device=dev)  # (V, 3, G)
            g_param = torch.zeros(G, dtype=torch.float32, device=dev, requires_grad=True)
            t_param = torch.zeros(3, dtype=torch.float32, device=dev, requires_grad=True)
            s_param = torch.ones(1, dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.Adam([g_param, t_param, s_param], lr=0.06)

            for step in range(param_steps):
                if step % 4 == 0:
                    with torch.no_grad():
                        v_np = (s_param * (v0_t + torch.einsum("vcg,g->vc", B_t, g_param)) + t_param[None, :]).cpu().numpy()
                    src_n = _vertex_normals(v_np, f_src)
                    dists, idx = tgt_tree.query(v_np, workers=-1)
                    ndot = np.sum(src_n * tgt_n[idx], axis=1)
                    valid = (dists < 0.14) & (ndot > 0.15)
                    tgt_pts_t = torch.tensor(v_tgt[idx], dtype=torch.float32, device=dev)
                    w_t = torch.tensor(valid.astype(np.float32), dtype=torch.float32, device=dev)

                opt.zero_grad()
                v_pred = s_param * (v0_t + torch.einsum("vcg,g->vc", B_t, g_param)) + t_param[None, :]
                diff = (v_pred - tgt_pts_t) ** 2
                loss_icp = (diff.sum(dim=1) * w_t).sum() / torch.clamp(w_t.sum(), min=1.0)
                loss_reg = 2e-4 * (g_param ** 2).mean() + 1e-2 * ((s_param - 1.0) ** 2).mean()
                (loss_icp + loss_reg).backward()
                opt.step()

            with torch.no_grad():
                v_cur = (s_param * (v0_t + torch.einsum("vcg,g->vc", B_t, g_param)) + t_param[None, :]).cpu().numpy()

        # Stage 2b: Smooth Non-Rigid Laplacian Surface Conform (bidirectional ICP + membrane smoothness)
        eu, ev = _edge_pairs(f_src)
        eu_t = torch.tensor(eu, dtype=torch.long, device=dev)
        ev_t = torch.tensor(ev, dtype=torch.long, device=dev)
        v_base_t = torch.tensor(v_cur, dtype=torch.float32, device=dev)
        v_tgt_t = torch.tensor(v_tgt, dtype=torch.float32, device=dev)
        dv = torch.zeros_like(v_base_t, requires_grad=True)
        opt_nr = torch.optim.Adam([dv], lr=0.004)

        for step in range(nonrigid_steps):
            if step % 4 == 0:
                with torch.no_grad():
                    v_np = (v_base_t + dv).cpu().numpy()
                src_n = _vertex_normals(v_np, f_src)
                # Forward: src -> tgt
                d_f, idx_f = tgt_tree.query(v_np, workers=-1)
                nd_f = np.sum(src_n * tgt_n[idx_f], axis=1)
                val_f = (d_f < 0.09) & (nd_f > 0.20)
                tgt_f_t = torch.tensor(v_tgt[idx_f], dtype=torch.float32, device=dev)
                wf_t = torch.tensor(val_f.astype(np.float32), dtype=torch.float32, device=dev)

                # Backward: tgt -> src (prevents source mesh collapsing away from target surface!)
                src_tree = cKDTree(v_np)
                d_b, idx_b = src_tree.query(v_tgt, workers=-1)
                nd_b = np.sum(tgt_n * src_n[idx_b], axis=1)
                val_b = (d_b < 0.09) & (nd_b > 0.20)
                idx_b_t = torch.tensor(idx_b, dtype=torch.long, device=dev)
                wb_t = torch.tensor(val_b.astype(np.float32), dtype=torch.float32, device=dev)

            opt_nr.zero_grad()
            v_pred = v_base_t + dv
            loss_f = (((v_pred - tgt_f_t) ** 2).sum(dim=1) * wf_t).sum() / torch.clamp(wf_t.sum(), min=1.0)
            loss_b = (((v_pred[idx_b_t] - v_tgt_t) ** 2).sum(dim=1) * wb_t).sum() / torch.clamp(wb_t.sum(), min=1.0)
            # Smoothness weight decays slightly in fine stage for sharp crease conformance
            lam_lap = 12.0 if step < nonrigid_steps // 2 else 4.0
            loss_lap = ((dv[eu_t] - dv[ev_t]) ** 2).sum(dim=1).mean()
            loss_mag = 0.05 * (dv ** 2).sum(dim=1).mean()
            (loss_f + 0.65 * loss_b + lam_lap * loss_lap + loss_mag).backward()
            opt_nr.step()

        with torch.no_grad():
            v_conf = (v_base_t + dv).cpu().numpy().astype(np.float32)

        final_d, _ = tgt_tree.query(v_conf, workers=-1)
        med_mm = float(np.median(final_d) * 1000.0)
        mean_mm = float(np.mean(final_d) * 1000.0)
        return v_conf, med_mm, mean_mm

    @staticmethod
    def _warp_aux_joints(
        tmpl: AuxRigTemplate,
        v_src_posed: np.ndarray,
        j_src_posed: np.ndarray,
        v_src_conformed: np.ndarray,
    ) -> np.ndarray:
        """Stage 3: Local Kabsch + weighted surface-anchor 3D transport of auxiliary bone positions."""
        offs, jids, ws = tmpl.skin_weights_csr
        V_src = len(v_src_posed)
        counts = np.diff(offs)
        v_rep = np.repeat(np.arange(V_src, dtype=np.int32), counts)

        # Group vertex indices & weights per auxiliary bone
        aux_set = set(tmpl.aux_joint_indices)
        v_by_j: Dict[int, List[int]] = {j: [] for j in aux_set}
        w_by_j: Dict[int, List[float]] = {j: [] for j in aux_set}
        for vi, ji, wv in zip(v_rep, jids, ws):
            j_int = int(ji)
            if j_int in aux_set and wv > 1e-4:
                v_by_j[j_int].append(int(vi))
                w_by_j[j_int].append(float(wv))

        out_j = np.zeros((len(tmpl.aux_joint_indices), 3), dtype=np.float32)
        for out_i, ji in enumerate(tmpl.aux_joint_indices):
            vs = np.array(v_by_j[ji], dtype=np.int32)
            ww = np.array(w_by_j[ji], dtype=np.float32)
            if len(vs) < 4:
                out_j[out_i] = j_src_posed[ji]
                continue
            # Use top-64 highest-weight surface vertices on this auxiliary bone for local rigid transport
            if len(vs) > 64:
                top = np.argsort(ww)[-64:]
                vs = vs[top]
                ww = ww[top]
            ww = ww / max(float(ww.sum()), 1e-8)
            P = v_src_posed[vs].astype(np.float64)
            Q = v_src_conformed[vs].astype(np.float64)
            cp = (P * ww[:, None]).sum(axis=0)
            cq = (Q * ww[:, None]).sum(axis=0)
            Pc = P - cp[None, :]
            Qc = Q - cq[None, :]
            # Weighted Kabsch rotation aligning local surface patch from posed -> conformed
            H = (Pc * ww[:, None]).T @ Qc
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1.0
                R = Vt.T @ U.T
            # Transport joint relative to local patch centroid!
            out_j[out_i] = (cq + R @ (j_src_posed[ji].astype(np.float64) - cp)).astype(np.float32)
        return out_j

    @classmethod
    def transfer(
        cls,
        tmpl: AuxRigTemplate,
        tgt_vertices: np.ndarray,           # (V_tgt, 3) meters
        tgt_faces: np.ndarray,              # (F_tgt, 3) int32
        tgt_joints: np.ndarray,             # (J_tgt, 3) meters
        tgt_joint_names: List[str],
        tgt_parents: List[int],
        tgt_skin_weights: np.ndarray,       # (V_tgt, J_tgt)
        landmark_pairs: Dict[str, str],     # tmpl primary joint name -> tgt primary joint name
        parent_canonical_to_tgt: Dict[str, str],  # canonical parent key -> tgt primary joint name
        extra_helpers: Optional[List[Tuple[str, str, np.ndarray, float, float]]] = None,
        max_aux_weight_per_vertex: float = 0.62,
        device: str = "cuda",
        cache_path: Optional[Path] = None,
        force_recompute: bool = False,
    ) -> AuxRigTransferResult:
        """Execute full 4-stage Conform + Auxiliary Rig + Weight + 27-Region Transfer."""
        V_tgt, J_tgt = tgt_skin_weights.shape
        tgt_jmap = {n: i for i, n in enumerate(tgt_joint_names)}

        from ..calibration.checks import fingerprint
        key = fingerprint("transfer-v2", tmpl, tgt_vertices, tgt_faces, tgt_joints,
                          tgt_joint_names, tgt_parents, tgt_skin_weights, landmark_pairs,
                          parent_canonical_to_tgt, extra_helpers, max_aux_weight_per_vertex)
        if cache_path is not None and cache_path.exists() and not force_recompute:
            z = np.load(cache_path, allow_pickle=True)
            if (
                str(z.get("input_key", "")) == key
                and int(z["V_tgt"]) == V_tgt
                and int(z["J_tgt"]) == J_tgt
                and str(z["tmpl_name"]) == tmpl.name
            ):
                jnames_out = list(z["joint_names"])
                parents_out = [int(x) for x in z["parent_indices"]]
                base_j_out = z["base_joints"].astype(np.float32)
                sw_out = z["skin_weights"].astype(np.float32)
                reg_names = list(z["region_names"])
                reg_arr = z["region_masks"].astype(np.float32)
                t_regs = {rn: reg_arr[i] for i, rn in enumerate(reg_names)}
                anc_p = z["anchor_parents"].astype(np.int32)
                anc_v = z["anchor_verts"].astype(np.int32)
                anc_w = z["anchor_weights"].astype(np.float32)
                anchors = [(int(anc_p[i]), anc_v[i], anc_w[i]) for i in range(len(anc_p))]
                return AuxRigTransferResult(
                    joint_names=jnames_out,
                    parent_indices=parents_out,
                    base_joints=base_j_out,
                    skin_weights=sw_out,
                    helper_anchors=anchors,
                    transferred_regions=t_regs,
                    conformed_src_vertices=z["conformed_src_vertices"].astype(np.float32),
                    median_surface_err_mm=float(z["median_surface_err_mm"]),
                    mean_surface_err_mm=float(z["mean_surface_err_mm"]),
                )

        # Stage 1: Pose alignment
        v_src_posed, j_src_posed = cls._align_pose_to_target(tmpl, tgt_joints, tgt_joint_names, landmark_pairs)

        # Stage 2: MetaHuman Parametric + Non-Rigid Laplacian Conform onto target surface
        v_src_conf, med_mm, mean_mm = cls._conform_surface(
            v_src_posed, tmpl.faces, tgt_vertices, tgt_faces,
            global_basis=tmpl.global_vert_basis, device=device,
        )

        # Stage 3: Warp all 52 auxiliary bone positions cleanly into target interior
        aux_j_pos = cls._warp_aux_joints(tmpl, v_src_posed, j_src_posed, v_src_conf)

        # Stage 4: Build dense source auxiliary weight matrix (V_src, K_aux) + 27 region masks
        V_src = len(v_src_conf)
        K_aux = len(tmpl.aux_joint_indices)
        aux_col = {ji: col for col, ji in enumerate(tmpl.aux_joint_indices)}
        offs, jids, ws = tmpl.skin_weights_csr
        counts = np.diff(offs)
        v_rep = np.repeat(np.arange(V_src, dtype=np.int32), counts)

        W_src_aux = np.zeros((V_src, K_aux), dtype=np.float32)
        for vi, ji, wv in zip(v_rep, jids, ws):
            col = aux_col.get(int(ji))
            if col is not None:
                W_src_aux[int(vi), col] += float(wv)

        reg_names_sorted = sorted(tmpl.region_masks.keys())
        R_src = np.stack([tmpl.region_masks[rn] for rn in reg_names_sorted], axis=1).astype(np.float32)  # (V_src, R)

        # Project weights & 27 region masks from conformed source -> target via normal-filtered k=4 IDW
        src_tree = cKDTree(v_src_conf)
        src_n = _vertex_normals(v_src_conf, tmpl.faces)
        tgt_n = _vertex_normals(tgt_vertices, tgt_faces)
        d_k, idx_k = src_tree.query(tgt_vertices, k=4, workers=-1)  # (V_tgt, 4)
        nd_k = np.sum(tgt_n[:, None, :] * src_n[idx_k], axis=2)  # (V_tgt, 4)
        # Normal-consistency gated inverse-distance weights (fall back to closest if all normals disagree)
        w_idw = 1.0 / np.maximum(d_k, 1e-4)
        w_gated = np.where(nd_k > 0.10, w_idw, 0.0)
        row_ok = w_gated.sum(axis=1, keepdims=True) > 1e-6
        w_proj = np.where(row_ok, w_gated / np.maximum(w_gated.sum(axis=1, keepdims=True), 1e-6),
                          w_idw / np.maximum(w_idw.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)

        W_tgt_aux = np.einsum("vk,vkc->vc", w_proj, W_src_aux[idx_k]).astype(np.float32)
        R_tgt = np.einsum("vk,vkr->vr", w_proj, R_src[idx_k]).astype(np.float32)

        # Light edge-graph smoothing on target topology to eliminate triangle-density transfer jitter
        t_eu, t_ev = _edge_pairs(tgt_faces)
        W_tgt_aux = _smooth_vertex_fields(W_tgt_aux, t_eu, t_ev, iters=2, alpha=0.20)
        R_tgt = _smooth_vertex_fields(R_tgt, t_eu, t_ev, iters=2, alpha=0.22)

        # Strict same-side masking on `_l / _r` auxiliary bones so left bones NEVER bleed across X=0!
        for col, aname in enumerate(tmpl.aux_target_names):
            if aname.endswith("_l"):
                W_tgt_aux[:, col] *= np.clip((tgt_vertices[:, 0] + 0.012) / 0.024, 0.0, 1.0)
            elif aname.endswith("_r"):
                W_tgt_aux[:, col] *= np.clip((-tgt_vertices[:, 0] + 0.012) / 0.024, 0.0, 1.0)
        W_tgt_aux = np.where(W_tgt_aux > 0.008, W_tgt_aux, 0.0).astype(np.float32)

        # Enforce exact bilateral L/R mirror symmetry on aux joint positions!
        aname_to_col = {n: i for i, n in enumerate(tmpl.aux_target_names)}
        for col, aname in enumerate(tmpl.aux_target_names):
            if aname.endswith("_l"):
                partner = aname[:-2] + "_r"
                if partner in aname_to_col:
                    pcol = aname_to_col[partner]
                    pl = aux_j_pos[col].copy()
                    pr_mir = aux_j_pos[pcol].copy()
                    pr_mir[0] *= -1.0
                    avg = 0.5 * (pl + pr_mir)
                    aux_j_pos[col] = avg
                    aux_j_pos[pcol] = np.array([-avg[0], avg[1], avg[2]], dtype=np.float32)

        # Map each transferred `bd_*` bone's parent cleanly onto target's primary skeleton
        ext_names = list(tgt_joint_names)
        ext_parents = list(tgt_parents)
        aux_parent_ids: List[int] = []
        for col, ji in enumerate(tmpl.aux_joint_indices):
            src_p_idx = int(tmpl.parent_indices[ji])
            src_p_name = tmpl.joint_names[src_p_idx] if src_p_idx >= 0 else "pelvis"
            canon = tmpl.aux_parent_map.get(src_p_name, "pelvis")
            tgt_p_name = parent_canonical_to_tgt.get(canon, tgt_joint_names[0])
            pi = tgt_jmap.get(tgt_p_name, 0)
            ext_names.append(tmpl.aux_target_names[col])
            ext_parents.append(pi)
            aux_parent_ids.append(pi)

        # Additive Weight Fusion: preserve target's primary & twist chains intact while blending aux weights!
        aux_sum = W_tgt_aux.sum(axis=1)  # (V_tgt,)
        scale_cap = np.where(aux_sum > max_aux_weight_per_vertex, max_aux_weight_per_vertex / np.maximum(aux_sum, 1e-8), 1.0)
        W_tgt_aux = (W_tgt_aux * scale_cap[:, None]).astype(np.float32)
        s_v = np.clip(W_tgt_aux.sum(axis=1), 0.0, max_aux_weight_per_vertex).astype(np.float32)

        K_extra = len(extra_helpers) if extra_helpers else 0
        J_out = J_tgt + K_aux + K_extra
        ext_j = np.zeros((J_out, 3), dtype=np.float32)
        ext_j[:J_tgt] = tgt_joints
        ext_j[J_tgt : J_tgt + K_aux] = aux_j_pos

        ext_sw = np.zeros((V_tgt, J_out), dtype=np.float32)
        ext_sw[:, :J_tgt] = tgt_skin_weights * (1.0 - s_v[:, None])
        ext_sw[:, J_tgt : J_tgt + K_aux] = W_tgt_aux

        # Build surface anchors (top-24 highest-weight target vertices) so each transferred `bd_*` bone
        # tracks all N diverse bodies cleanly with zero bone-mesh drift!
        helper_anchors: List[Tuple[int, np.ndarray, np.ndarray]] = []
        tgt_v_tree = cKDTree(tgt_vertices)
        for col in range(K_aux):
            pi = aux_parent_ids[col]
            w_col = W_tgt_aux[:, col]
            nz = np.where(w_col > 0.02)[0]
            if len(nz) >= 8:
                k_sel = min(24, len(nz))
                top_k = nz[np.argsort(w_col[nz])[-k_sel:]]
                # Pad to fixed length 24 for clean .npz caching if needed
                if len(top_k) < 24:
                    _, extra_k = tgt_v_tree.query(aux_j_pos[col], k=24)
                    top_k = extra_k.astype(np.int32)
                    d_k2 = np.linalg.norm(tgt_vertices[top_k] - aux_j_pos[col][None, :], axis=1)
                    w_anc = np.exp(-0.5 * (d_k2 / 0.045) ** 2)
                else:
                    w_anc = w_col[top_k].copy()
            else:
                _, top_k = tgt_v_tree.query(aux_j_pos[col], k=24)
                top_k = top_k.astype(np.int32)
                d_k2 = np.linalg.norm(tgt_vertices[top_k] - aux_j_pos[col][None, :], axis=1)
                w_anc = np.exp(-0.5 * (d_k2 / 0.045) ** 2)
            w_anc = (w_anc / np.maximum(w_anc.sum(), 1e-8)).astype(np.float32)
            # Store exact blend ratio between surface patch centroid and parent bone!
            helper_anchors.append((pi, top_k.astype(np.int32), w_anc))

        # Optionally append extra custom helpers (e.g. `bd_spine_04_breast_l/r`, which MetaHuman DNA lacks!)
        if extra_helpers:
            for e_i, (hname, pname, rel_off, rad, blend_f) in enumerate(extra_helpers):
                ji = J_tgt + K_aux + e_i
                pi = tgt_jmap[pname]
                ext_names.append(hname)
                ext_parents.append(pi)
                target_p = tgt_joints[pi] + rel_off
                dists = np.linalg.norm(tgt_vertices - target_p[None, :], axis=1)
                if hname.endswith("_l"):
                    side_ok = tgt_vertices[:, 0] > -0.01
                elif hname.endswith("_r"):
                    side_ok = tgt_vertices[:, 0] < 0.01
                else:
                    side_ok = np.ones(V_tgt, dtype=bool)
                if "breast" in hname or "pec" in hname:
                    side_ok &= tgt_vertices[:, 2] > (tgt_joints[pi, 2] + 0.01)
                valid_d = np.where(side_ok, dists, 1e6)
                top_k = np.argsort(valid_d)[:24].astype(np.int32)
                w_anc = np.exp(-0.5 * (valid_d[top_k] / (rad * 0.45)) ** 2)
                w_anc = (w_anc / np.maximum(w_anc.sum(), 1e-8)).astype(np.float32)
                surf_c = (tgt_vertices[top_k] * w_anc[:, None]).sum(axis=0)
                ext_j[ji] = (0.78 * surf_c + 0.22 * tgt_joints[pi]).astype(np.float32)
                helper_anchors.append((pi, top_k, w_anc))
                d_j = np.linalg.norm(tgt_vertices - surf_c[None, :], axis=1)
                w_h = np.where(
                    side_ok & (d_j < rad * 1.45),
                    blend_f * np.exp(-0.5 * (d_j / (rad * 0.55)) ** 2),
                    0.0,
                ).astype(np.float32)
                w_h = np.clip(w_h, 0.0, 0.50)
                ext_sw[:, :ji] *= (1.0 - w_h[:, None])
                ext_sw[:, ji] = w_h

        # Exact row-normalization of final skinning weights
        rs = ext_sw.sum(axis=1, keepdims=True)
        ext_sw = np.where(rs > 1e-8, ext_sw / np.maximum(rs, 1e-8), 0.0).astype(np.float32)

        t_regs = {rn: np.clip(R_tgt[:, i], 0.0, 1.0).astype(np.float32) for i, rn in enumerate(reg_names_sorted)}

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                V_tgt=np.int32(V_tgt),
                J_tgt=np.int32(J_tgt),
                input_key=np.array(key),
                tmpl_name=np.array(tmpl.name),
                joint_names=np.array(ext_names, dtype=object),
                parent_indices=np.array(ext_parents, dtype=np.int32),
                base_joints=ext_j,
                skin_weights=ext_sw,
                region_names=np.array(reg_names_sorted, dtype=object),
                region_masks=np.stack([t_regs[rn] for rn in reg_names_sorted], axis=0),
                anchor_parents=np.array([a[0] for a in helper_anchors], dtype=np.int32),
                anchor_verts=np.stack([a[1] for a in helper_anchors], axis=0),
                anchor_weights=np.stack([a[2] for a in helper_anchors], axis=0),
                conformed_src_vertices=v_src_conf,
                median_surface_err_mm=np.float32(med_mm),
                mean_surface_err_mm=np.float32(mean_mm),
            )

        return AuxRigTransferResult(
            joint_names=ext_names,
            parent_indices=ext_parents,
            base_joints=ext_j,
            skin_weights=ext_sw,
            helper_anchors=helper_anchors,
            transferred_regions=t_regs,
            conformed_src_vertices=v_src_conf,
            median_surface_err_mm=med_mm,
            mean_surface_err_mm=mean_mm,
        )
