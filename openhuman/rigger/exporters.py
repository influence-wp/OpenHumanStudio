"""Exporters: OpenRig self-contained bundle (.openrig), Standard Binary glTF 2.0 (.glb), and OBJ.

The glTF 2.0 (.glb) exporter writes a 100% spec-compliant rigged asset containing:
- Triangle mesh (POSITION, NORMAL, indices)
- Complete joint node hierarchy + glTF skin (inverseBindMatrices + JOINTS_0 + WEIGHTS_0)
- Optional baked facial expression Morph Targets (`targets` + `extras.targetNames`)
Opens natively in Blender, Maya, Three.js, Unity, Godot, Unreal, and Windows 3D Viewer!
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import struct
import numpy as np
import torch

from ..conformer.alignment import compute_vertex_normals
from ..core.rig_logic import OpenRigLogic
from ..core.skinning import compute_bind_matrices, euler_xyz_to_matrix, matrix_to_quaternion
from .rig_regenerator import RegeneratedCharacter


def export_obj(vertices: np.ndarray, faces: np.ndarray, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in vertices]
    lines.extend([f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}" for f in faces])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_openrig_bundle(char: RegeneratedCharacter, out_dir: str | Path) -> Path:
    """Save a complete UE-free OpenRig bundle containing Body Rig, Face Rig, Accessories, and Metadata."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": char.name,
        "has_body_rig": char.body_rig is not None,
        "has_face_rig": char.face_rig is not None,
        "accessory_names": list(char.face_accessories.keys()),
        "body_measurements": char.body_measurements,
    }
    (root / "character_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if char.body_rig is not None:
        char.body_rig.save(root / "body_rig")
    if char.face_rig is not None:
        char.face_rig.save(root / "face_rig")
    for acc_name, (av, af) in char.face_accessories.items():
        export_obj(av, af, root / "accessories" / f"{acc_name}.obj")
    return root


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def export_glb(
    rig: OpenRigLogic,
    out_path: str | Path,
    bake_morph_targets: bool = True,
    max_morph_targets: int = 32,
) -> Path:
    """Export an OpenRigLogic (Body or Face) to standard Binary glTF 2.0 (.glb) with Skeleton + Skin + Morph Targets."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    verts = rig.neutral_vertices.detach().cpu().numpy().astype(np.float32)  # (V, 3)
    faces = rig.faces.astype(np.uint32)  # (F, 3)
    normals = compute_vertex_normals(verts, faces).astype(np.float32)
    skin_w = rig.skin_weights.detach().cpu().numpy().astype(np.float32)  # (V, J)
    skel = rig.skeleton
    V = verts.shape[0]
    J = skel.num_joints

    # Top-4 skin weights per vertex (glTF 2.0 standard JOINTS_0 / WEIGHTS_0)
    joints4 = np.zeros((V, 4), dtype=np.uint16)
    weights4 = np.zeros((V, 4), dtype=np.float32)
    k = min(4, J)
    for v in range(V):
        top = np.argsort(-skin_w[v])[:k]
        w = np.maximum(skin_w[v, top], 0.0)
        s = float(w.sum())
        if s > 1e-8:
            w /= s
        else:
            top = np.zeros(k, dtype=np.int64)
            w = np.zeros(k, dtype=np.float32)
            w[0] = 1.0
        joints4[v, :k] = top.astype(np.uint16)
        weights4[v, :k] = w

    # Inverse bind matrices (glTF uses column-major 4x4 float32 -> transpose each matrix!)
    with torch.no_grad():
        _, inv_bind = compute_bind_matrices(rig.rest_t, rig.rest_r, skel.parent_indices)
        inv_bind_np = inv_bind.detach().cpu().numpy().astype(np.float32)  # (J, 4, 4) row-major
    inv_bind_col_major = np.ascontiguousarray(inv_bind_np.transpose(0, 2, 1))

    # Optional baked morph targets for 1-way raw facial expressions (so standard engines get instant Blendshapes!)
    morph_names: List[str] = []
    morph_deltas: List[np.ndarray] = []
    if bake_morph_targets and rig.schema.num_raw_controls > 0:
        n_morphs = min(rig.schema.num_raw_controls, max_morph_targets)
        with torch.no_grad():
            for i in range(n_morphs):
                rc = torch.zeros(rig.schema.num_raw_controls, dtype=torch.float32, device=rig.neutral_vertices.device)
                rc[i] = 1.0
                ev = rig(raw_controls=rc).vertices.detach().cpu().numpy().astype(np.float32)
                delta = ev - verts
                if float(np.max(np.abs(delta))) > 1e-5:
                    morph_names.append(rig.schema.raw_control_names[i])
                    morph_deltas.append(delta)

    # Assemble binary buffer & glTF bufferViews/accessors
    bin_chunks: List[bytes] = []
    buffer_views: List[Dict] = []
    accessors: List[Dict] = []
    byte_offset = 0

    def add_accessor(
        arr: np.ndarray,
        component_type: int,
        acc_type: str,
        target: Optional[int] = None,
        with_minmax: bool = False,
    ) -> int:
        nonlocal byte_offset
        raw = _pad4(np.ascontiguousarray(arr).tobytes())
        bv_idx = len(buffer_views)
        bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(arr.tobytes())}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_chunks.append(raw)
        byte_offset += len(raw)

        acc: Dict = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = arr.min(axis=0).astype(float).tolist()
            acc["max"] = arr.max(axis=0).astype(float).tolist()
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_accessor(verts, 5126, "VEC3", target=34962, with_minmax=True)
    nrm_acc = add_accessor(normals, 5126, "VEC3", target=34962)
    jnt_acc = add_accessor(joints4, 5123, "VEC4", target=34962)
    wgt_acc = add_accessor(weights4, 5126, "VEC4", target=34962)
    idx_acc = add_accessor(faces.reshape(-1), 5125, "SCALAR", target=34963)
    ibm_acc = add_accessor(inv_bind_col_major, 5126, "MAT4")

    primitive_targets = []
    for delta in morph_deltas:
        d_acc = add_accessor(delta.astype(np.float32), 5126, "VEC3", target=34962, with_minmax=True)
        primitive_targets.append({"POSITION": d_acc})

    # Build glTF nodes: node 0 = Mesh, nodes 1..J = Skeleton Joints
    rest_t_np = rig.rest_t.detach().cpu().numpy().astype(float)
    rest_q_np = matrix_to_quaternion(euler_xyz_to_matrix(rig.rest_r)).detach().cpu().numpy().astype(float)

    children_map: Dict[int, List[int]] = {j: [] for j in range(J)}
    root_joints: List[int] = []
    for j, p in enumerate(skel.parent_indices):
        if p < 0:
            root_joints.append(j)
        else:
            children_map[p].append(j)

    nodes: List[Dict] = [
        {
            "name": f"{skel.joint_names[0]}_Mesh",
            "mesh": 0,
            "skin": 0,
        }
    ]
    for j in range(J):
        node: Dict = {
            "name": skel.joint_names[j],
            "translation": rest_t_np[j].tolist(),
            "rotation": rest_q_np[j].tolist(),
        }
        if children_map[j]:
            node["children"] = [1 + c for c in children_map[j]]
        nodes.append(node)

    primitive: Dict = {
        "attributes": {
            "POSITION": pos_acc,
            "NORMAL": nrm_acc,
            "JOINTS_0": jnt_acc,
            "WEIGHTS_0": wgt_acc,
        },
        "indices": idx_acc,
        "mode": 4,
    }
    mesh_def: Dict = {"name": "OpenHumanMesh", "primitives": [primitive]}
    if primitive_targets:
        primitive["targets"] = primitive_targets
        mesh_def["weights"] = [0.0] * len(primitive_targets)
        mesh_def["extras"] = {"targetNames": morph_names}

    bin_blob = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "OpenHumanStudio"},
        "scene": 0,
        "scenes": [{"nodes": [0] + [1 + rj for rj in root_joints]}],
        "nodes": nodes,
        "meshes": [mesh_def],
        "skins": [
            {
                "name": "OpenHumanSkin",
                "inverseBindMatrices": ibm_acc,
                "joints": [1 + j for j in range(J)],
                "skeleton": 1 + root_joints[0] if root_joints else 1,
            }
        ],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob

    out.write_bytes(header + json_chunk + bin_chunk)
    return out
