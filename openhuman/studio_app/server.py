"""Industrial v2 FastAPI backend with zero-copy Binary Float32 streaming (<5 ms latency, 60 FPS sculpting)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import json
import struct
import tempfile
import numpy as np
import psutil
import trimesh
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from ..anim_driver.curve_retargeter import CurveRetargeter
from ..conformer.body_conformer import BodyConformConfig
from ..conformer.face_conformer import FaceConformConfig
from ..core.body_model import BodyModel
from ..core.specs import MeasurementContourSpec
from ..rigger.character_editor import CharacterEditor
from ..rigger.exporters import export_glb, export_openrig_bundle
from ..rigger.rig_regenerator import RegeneratedCharacter, RigRegenerator
from ..trainer.train_face import TrainedFacePackage


STATIC_DIR = Path(__file__).parent / "static"
DOCS_HTML = Path(__file__).resolve().parents[2] / "docs" / "OpenHumanStudio_Technical_Spec_v2.html"

# High-contrast 20-color qualitative palette for anatomical region/patch visualization
REGION_PALETTE_HEX: List[str] = [
    "#5b8def", "#f26457", "#34c77b", "#f5a623", "#a86cf5",
    "#2cc4cb", "#f272b6", "#9ad14b", "#ff7f4d", "#6c7ef7",
    "#38bdf8", "#e85d75", "#14b8a6", "#eab308", "#c084fc",
    "#fb923c", "#4ade80", "#f43f5e", "#60a5fa", "#a3e635",
]


def _hex_to_rgb01(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def _build_region_weight_matrix(num_vertices: int, regions) -> Tuple[List[str], np.ndarray]:
    """Build normalized effective region weight matrix W_norm (R, V) matching exact runtime blending."""
    names = [r.name for r in regions]
    R = len(regions)
    W = np.zeros((R, num_vertices), dtype=np.float32)
    for i, r in enumerate(regions):
        W[i, r.vertex_indices] = np.maximum(r.weights.astype(np.float32), 0.0)
    wsum = W.sum(axis=0, keepdims=True)
    W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
    return names, W_norm


def _pack_mesh_binary(vertices: np.ndarray, joints: np.ndarray, meta: Dict) -> Response:
    """Zero-copy binary Float32 packet: [meta_len, nV, nJ] (u32x3) + padded meta JSON + verts f32 + joints f32."""
    v_f32 = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1)
    j_f32 = np.ascontiguousarray(joints, dtype=np.float32).reshape(-1)
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    header = struct.pack("<III", len(meta_bytes), int(v_f32.size), int(j_f32.size))
    blob = header + meta_bytes + (b"\x00" * pad_len) + v_f32.tobytes() + j_f32.tobytes()
    return Response(content=blob, media_type="application/octet-stream")


class BodySemanticsRequest(BaseModel):
    semantics: Dict[str, float]


class BodyGlobalRequest(BaseModel):
    global_sigmas: List[float]
    uniform_scale: float = 1.0


class BodyRegionalRequest(BaseModel):
    region_name: str
    mode_sigmas: List[float]
    symmetric: bool = True
    mode_offset: int = Field(default=0, ge=0)
    push_undo: bool = False


class BodyAttributeRequest(BaseModel):
    attribute: str = "both"  # "both" | "skeleton" | "shape"


class BodySkeletonPropRequest(BaseModel):
    proportions: Dict[str, float]


class BodySkinModeRequest(BaseModel):
    skin_mode_deltas: List[float]


class BodyPoseRigRequest(BaseModel):
    arm_l_raise: float = 0.0
    arm_r_raise: float = 0.0
    elbow_l_bend: float = 0.0
    leg_l_raise: float = 0.0
    spine_twist: float = 0.0


class BodyMeasurementRequest(BaseModel):
    targets: Dict[str, float]
    replace: bool = True
    steps: int = 2
    fat_mode: Optional[str] = None
    scale_by_height: bool = True
    unlock_ranges: bool = False
    push_undo: bool = False


class BodySculptExtRequest(BaseModel):
    values: Dict[str, float]
    scale_by_height: bool = True
    unlock_ranges: bool = False
    push_undo: bool = False


class BodyBlendCircleRequest(BaseModel):
    x: float
    y: float
    region: str = "whole"
    attribute: str = "both"
    symmetric: bool = True
    push_undo: bool = False


class FaceLandmarkDragRequest(BaseModel):
    landmark_id: str
    delta_xyz: List[float]
    mode: str = "sculpt"  # "sculpt" (Patch PCA Cholesky) | "precision" (Wendland C2 RBF)
    symmetric: bool = True
    regularization: float = 0.03
    radius_mm: Optional[float] = None
    push_undo: bool = False


class FaceLandmarkPinRequest(BaseModel):
    landmark_id: str
    symmetric: bool = True


class FaceSmoothRequest(BaseModel):
    strength: float = 0.0
    push_undo: bool = False


class FaceBlendCircleRequest(BaseModel):
    x: float
    y: float
    patch_name: str = "global"
    blend_mode: str = "both"  # "both" | "features" | "proportions"
    symmetric: bool = True
    push_undo: bool = False


class FaceExpressionPresetRequest(BaseModel):
    preset: str = "neutral"


class CustomMeasurementRequest(BaseModel):
    name: str
    kind: str  # "circumference" | "axis" | "indexed_line" | "sampled_line" | "distance"
    vertex_indices: List[int] = []
    slice_y_ratio: Optional[float] = None  # optional helper: auto-extract torso ring at height ratio in [0, 1]
    axis: int = 1
    solve_stage: int = 2
    solve_regions: List[str] = []


class FaceSemanticsRequest(BaseModel):
    semantics: Dict[str, float]


class FacePatchRequest(BaseModel):
    patch_name: str
    scale: float = 1.0
    translation: List[float] = [0.0, 0.0, 0.0]
    mode_sigmas: List[float] = []
    symmetric: bool = True


class FaceRegionRequest(BaseModel):
    patch_name: str
    scale: Optional[float] = Field(default=None, ge=0.5, le=1.8)
    translation: Optional[Tuple[float, float, float]] = None
    rotation_deg: Optional[Tuple[float, float, float]] = None
    mode_sigmas: List[float] = []
    mode_offset: int = Field(default=0, ge=0)
    symmetric: bool = True
    push_undo: bool = False


class FaceCurvesRequest(BaseModel):
    curves: Dict[str, float]
    joint_gain: Optional[float] = None
    bs_gain: Optional[float] = None
    psd_gain: Optional[float] = None
    region_gains: Optional[Dict[str, float]] = None
    skin_mode_deltas: Optional[List[float]] = None


class FaceTeethRequest(BaseModel):
    properties: Dict[str, float]
    preview_jaw_open: Optional[float] = None


class FaceModeRequest(BaseModel):
    mode: str = "sculpt"  # "sculpt" | "animate"


class CreatureBonePropRequest(BaseModel):
    proportions: Dict[str, float]


class CreatureRetargetRequest(BaseModel):
    arkit_curves: Dict[str, float]


def create_app(editor: CharacterEditor, export_dir: Path, profiles=None, metacha_dir=None) -> FastAPI:
    from .calibration import calibration_routes
    app = FastAPI(title="OpenHumanStudio v2 — 60 FPS Binary Character & RigLogic Studio")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    root = Path(__file__).resolve().parents[2]
    calibration = calibration_routes(root)
    app.include_router(calibration)
    three = root / "benchmarks/humanoit/node_modules/three"
    local = (three / "build/three.module.js").is_file()

    @app.get("/api/metacha/lib/{file:path}")
    def module(file: str):
        if file not in ("build/three.module.js", "build/three.core.js", "examples/jsm/controls/OrbitControls.js"):
            raise HTTPException(404)
        if not (three / file).is_file():
            raise HTTPException(404)
        return FileResponse(three / file, media_type="text/javascript")

    def page(name):
        html = (STATIC_DIR / name).read_text(encoding="utf-8")
        return html.replace("data-calibration", "" if calibration.routes else 'style="display:none"')

    if profiles or metacha_dir is not None:
        from .metacha import discover, metacha_routes
        if profiles is None:
            profiles = discover(metacha_dir)
        app.include_router(metacha_routes(profiles, _pack_mesh_binary, metacha_dir, export_dir))

    @app.get("/classic", response_class=HTMLResponse)
    def classic() -> str:
        return page("index.html")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        if not profiles:
            return classic()
        prefix = "/api/metacha/lib/" if local else "https://unpkg.com/three@0.181.2/"
        return page("metacha.html").replace("__THREE__/", prefix)

    @app.get("/docs-spec", response_class=HTMLResponse)
    def docs_spec() -> str:
        if not DOCS_HTML.exists():
            raise HTTPException(404, "Technical specification HTML not found")
        return DOCS_HTML.read_text(encoding="utf-8")

    def body_region_controls() -> Dict:
        bm, st = editor.body_model, editor.body_state
        return {
            name: {
                "shape": (st.regional_coeffs[name] / np.maximum(bm.regional_stds[name], 1e-4)).tolist(),
                "joint": (st.regional_joint_coeffs[name] / np.maximum(bm.regional_joint_stds[name], 1e-4)).tolist()
                if name in st.regional_joint_coeffs and name in bm.regional_joint_stds else [],
            }
            for name in bm.region_names
        }

    def face_region_controls() -> Dict:
        st = editor.face_state
        return {
            p.name: {
                "scale": float(st.scales[i]),
                "translation": st.translations[i].tolist(),
                "rotation_deg": np.rad2deg(st.rotations_xyz[i]).tolist(),
                "shape": (st.pca_weights[i] / np.maximum(p.pca_stds, 1e-4)).tolist(),
            }
            for i, p in enumerate(editor.face_package.patch_model.patches)
        }

    @app.get("/api/info")
    def get_info() -> Dict:
        info: Dict = {
            "has_body": editor.body_model is not None,
            "has_face": editor.face_package is not None,
            "has_creature": editor.creature_package is not None,
        }
        if editor.body_model is not None:
            bm = editor.body_model
            ev = editor.evaluate_body_fast(evaluate_pose=True)
            sem_info = []
            if bm.semantic_map:
                for i, sname in enumerate(bm.semantic_map.semantic_names):
                    sem_info.append({
                        "name": sname,
                        "min": float(bm.semantic_map.semantic_min[i]),
                        "max": float(bm.semantic_map.semantic_max[i]),
                        "val": float(editor.body_state.semantic_values.get(sname, bm.semantic_map.semantic_mean[i])),
                    })
            info["body"] = {
                "hierarchical_mode": bm.hierarchical_mode,
                "num_vertices": bm.archetype.num_vertices,
                "num_faces": bm.archetype.num_faces,
                "num_joints": bm.archetype.skeleton.num_joints,
                "joint_names": bm.archetype.skeleton.joint_names,
                "parent_indices": [int(p) for p in bm.archetype.skeleton.parent_indices],
                "surface_joints": sorted(int(k) for k in bm.archetype.skeleton.surface_joint_vertex_map.keys()),
                "num_global_modes": bm.num_global_modes,
                "num_sym_controls": len(bm.sym_control_names) if bm.hierarchical_mode else bm.num_global_modes,
                "num_gui_controls": len(bm.gui_control_names),
                "num_raw_controls": bm.num_raw_controls,
                "num_raw_joint_controls": bm.num_raw_joint_controls,
                "num_raw_shape_controls": bm.num_raw_shape_controls,
                "regions": {r: bm.regional_mode_counts[r] for r in bm.region_names},
                "region_controls": body_region_controls(),
                "vertex_regions": _build_region_weight_matrix(bm.archetype.num_vertices, bm.archetype.regions)[1].argmax(axis=0).tolist(),
                "region_joint_modes": {r: bm.regional_joint_mode_counts.get(r, 0) for r in bm.region_names},
                "region_palette": {r: REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)] for i, r in enumerate(bm.region_names)},
                "body_attribute": editor.body_state.body_attribute,
                "semantics": sem_info,
                "skeleton_proportions": [sp.to_dict() for sp in bm.archetype.skeleton_proportions],
                "skin_pca_modes": bm.skin_pca.total_modes if bm.skin_pca else 0,
                "rbf_pca_modes": bm.rbf_pca.total_modes if bm.rbf_pca else 0,
                "measurements": ev["measurements"],
                "fitted_measurements": editor.get_body_fitted_measurements(),
                "measurement_specs": [m.to_dict() for m in bm.archetype.measurements],
                "variable_ranges": editor.get_body_variable_ranges(scale_by_height=True, unlock=False),
                "sculpt_ext": editor.body_state.sculpt_ext.to_dict(),
                "fat_mode": editor.body_state.fat_mode,
                "body_donors": ["Petite", "Athletic", "Curvy"],
                "aist_survey": editor.get_body_aist_survey(),
            }
        if editor.face_package is not None:
            fp = editor.face_package
            pm = fp.patch_model
            schema = fp.base_rig.schema
            fsem_info = []
            if fp.semantic_map:
                for i, sname in enumerate(fp.semantic_map.semantic_names):
                    fsem_info.append({
                        "name": sname,
                        "min": float(fp.semantic_map.semantic_min[i]),
                        "max": float(fp.semantic_map.semantic_max[i]),
                        "val": float(editor.face_semantics.get(sname, fp.semantic_map.semantic_mean[i])),
                    })
            info["face"] = {
                "num_vertices": pm.archetype.num_vertices,
                "num_faces": pm.archetype.num_faces,
                "num_joints": pm.archetype.skeleton.num_joints,
                "joint_names": pm.archetype.skeleton.joint_names,
                "parent_indices": [int(p) for p in pm.archetype.skeleton.parent_indices],
                "patches": {p.name: int(p.pca_modes.shape[1]) for p in pm.patches},
                "region_controls": face_region_controls(),
                "vertex_regions": face_region_weights().argmax(axis=0).tolist(),
                "patch_palette": {p.name: REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)] for i, p in enumerate(pm.patches)},
                "semantics": fsem_info,
                "expression_regions": [er.to_dict() for er in pm.archetype.expression_regions],
                "gui_controls": schema.gui_control_names,
                "gui_min": fp.base_rig.gui_min.detach().cpu().numpy().tolist(),
                "gui_max": fp.base_rig.gui_max.detach().cpu().numpy().tolist(),
                "animated_map_names": schema.animated_map_names,
                "face_skin_pca_modes": fp.face_skin_pca.total_modes if fp.face_skin_pca else 0,
                "has_teeth": bool(editor._teeth_base),
                "teeth_properties": editor.teeth_props.to_dict(),
                "landmarks": editor.get_face_landmarks(),
                "expression_presets": [
                    "neutral", "smile", "laugh", "surprise", "brow_furrow",
                    "brow_query", "concern", "blink", "teeth",
                ],
                "face_donors": ["Soft", "Angular", "Broad"],
            }
        if editor.creature_package is not None:
            cp = editor.creature_package
            pm = cp.patch_model
            arch = pm.archetype
            schema = cp.base_rig.schema
            csem_info = []
            if cp.semantic_map:
                for i, sname in enumerate(cp.semantic_map.semantic_names):
                    csem_info.append({
                        "name": sname,
                        "min": float(cp.semantic_map.semantic_min[i]),
                        "max": float(cp.semantic_map.semantic_max[i]),
                        "val": float(editor.creature_semantics.get(sname, cp.semantic_map.semantic_mean[i])),
                    })
            info["creature"] = {
                "name": arch.name,
                "character_type": arch.character_type,
                "symmetry_mode": arch.symmetry_mode,
                "num_vertices": arch.num_vertices,
                "num_faces": arch.num_faces,
                "num_joints": arch.skeleton.num_joints,
                "joint_names": arch.skeleton.joint_names,
                "parent_indices": [int(p) for p in arch.skeleton.parent_indices],
                "organs": [o.to_dict() for o in arch.organs],
                "patches": {p.name: int(p.pca_modes.shape[1]) for p in pm.patches},
                "patch_palette": {p.name: REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)] for i, p in enumerate(pm.patches)},
                "skeleton_proportions": [sp.to_dict() for sp in arch.skeleton_proportions],
                "semantics": csem_info,
                "expression_regions": [er.to_dict() for er in arch.expression_regions],
                "gui_controls": schema.gui_control_names,
                "gui_min": cp.base_rig.gui_min.detach().cpu().numpy().tolist(),
                "gui_max": cp.base_rig.gui_max.detach().cpu().numpy().tolist(),
                "psd_names": [r.name for r in schema.psd_rules],
                "animated_map_names": schema.animated_map_names,
                "has_retargeter": editor.creature_retargeter is not None,
            }
        return info

    @app.get("/api/mesh/{domain}/init")
    def mesh_init_binary(domain: str) -> Response:
        """Initial binary mesh download: [nV, nF, nJ] (u32x3) + verts(f32) + faces(u32) + joints(f32)."""
        if domain == "body" and editor.body_model is not None:
            ev = editor.evaluate_body_fast(evaluate_pose=True)
            v = np.ascontiguousarray(ev["vertices"], dtype=np.float32).reshape(-1)
            f = np.ascontiguousarray(editor.body_model.archetype.faces, dtype=np.uint32).reshape(-1)
            j = np.ascontiguousarray(ev["world_joints"], dtype=np.float32).reshape(-1)
        elif domain == "face" and editor.face_package is not None:
            fev = editor.evaluate_face(with_expressions=True, include_teeth=True)
            f_comb, _, _, _ = editor.get_face_combined_topology()
            v = np.ascontiguousarray(fev["vertices"], dtype=np.float32).reshape(-1)
            f = np.ascontiguousarray(f_comb, dtype=np.uint32).reshape(-1)
            j = np.ascontiguousarray(fev["world_joints"], dtype=np.float32).reshape(-1)
        elif domain == "creature" and editor.creature_package is not None:
            cev = editor.evaluate_creature(with_expressions=True)
            v = np.ascontiguousarray(cev["vertices"], dtype=np.float32).reshape(-1)
            f = np.ascontiguousarray(editor.creature_package.patch_model.archetype.faces, dtype=np.uint32).reshape(-1)
            j = np.ascontiguousarray(cev["world_joints"], dtype=np.float32).reshape(-1)
        else:
            raise HTTPException(404, f"Domain '{domain}' not loaded")
        hdr = struct.pack("<III", int(v.size), int(f.size), int(j.size))
        return Response(content=hdr + v.tobytes() + f.tobytes() + j.tobytes(), media_type="application/octet-stream")

    @app.get("/api/mesh/{domain}/base_colors")
    def mesh_base_colors(domain: str) -> Response:
        """Anatomical base vertex colors (f32x3*V): skin clay, sclera+iris/pupil eyeballs, and tongue tint."""
        if domain == "body" and editor.body_model is not None:
            V = editor.body_model.archetype.num_vertices
            cols = np.tile(np.array([[0.82, 0.73, 0.66]], dtype=np.float32), (V, 1))
            return Response(content=cols.tobytes(), media_type="application/octet-stream")
        if domain == "face" and editor.face_package is not None:
            rig = editor.face_package.base_rig
            v0 = rig.neutral_vertices.detach().cpu().numpy()
            sw = rig.skin_weights.detach().cpu().numpy()
            jnames = rig.skeleton.joint_names
            V = v0.shape[0]
            cols = np.tile(np.array([[0.82, 0.73, 0.66]], dtype=np.float32), (V, 1))
            # Tongue shading
            tongue_idx = [i for i, n in enumerate(jnames) if "tongue" in n.lower()]
            if tongue_idx:
                t_mask = sw[:, tongue_idx].sum(axis=1) > 0.45
                cols[t_mask] = np.array([0.74, 0.43, 0.46], dtype=np.float32)
            # Eyeball sclera + iris + pupil shading so gaze & eyelid closure are unmistakably readable
            for eye_name in ("eye.L", "eye.R", "eye_l", "eye_r"):
                if eye_name in jnames:
                    ei = jnames.index(eye_name)
                    emask = sw[:, ei] > 0.5
                    if np.any(emask):
                        pts = v0[emask]
                        # Front pole is highest +Z vertex on this eyeball
                        front_pole = pts[int(np.argmax(pts[:, 2]))]
                        d_xy = np.linalg.norm(pts[:, :2] - front_pole[:2], axis=1)
                        is_front = pts[:, 2] > (pts[:, 2].max() - 0.006)
                        ecols = np.tile(np.array([[0.95, 0.95, 0.96]], dtype=np.float32), (len(pts), 1))
                        ecols[is_front & (d_xy < 0.0065)] = np.array([0.24, 0.34, 0.44], dtype=np.float32)
                        ecols[is_front & (d_xy < 0.0032)] = np.array([0.05, 0.06, 0.08], dtype=np.float32)
                        cols[emask] = ecols
            # Append ivory tooth crowns & natural gum pink colors for upper & lower teeth arches
            if editor._teeth_base:
                t_parts = []
                for key in ("teeth_upper", "teeth_lower"):
                    _, _, meta = editor._teeth_base[key]
                    is_gum = meta[:, 2] > 0.5
                    tc = np.tile(np.array([[0.94, 0.92, 0.87]], dtype=np.float32), (len(meta), 1))
                    tc[is_gum] = np.array([0.80, 0.47, 0.50], dtype=np.float32)
                    t_parts.append(tc)
                cols = np.concatenate([cols] + t_parts, axis=0)
            return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")
        if domain == "creature" and editor.creature_package is not None:
            rig = editor.creature_package.base_rig
            arch = editor.creature_package.patch_model.archetype
            v0 = rig.neutral_vertices.detach().cpu().numpy()
            sw = rig.skin_weights.detach().cpu().numpy()
            jnames = rig.skeleton.joint_names
            V = v0.shape[0]
            # Creature base skin clay (distinct cool olive-slate organic tint)
            cols = np.tile(np.array([[0.50, 0.59, 0.52]], dtype=np.float32), (V, 1))
            # Dark crimson oral cavity interior so wide jaw_roar reveals an unmistakable beast maw!
            oral_mask = (
                (np.abs(v0[:, 0]) < 0.048)
                & (v0[:, 1] > -0.056)
                & (v0[:, 1] < -0.030)
                & (v0[:, 2] > 0.040)
                & (v0[:, 2] < 0.095)
            )
            cols[oral_mask] = np.array([0.24, 0.09, 0.11], dtype=np.float32)
            # Data-driven OrganSpec shading (works for 1 cyclops eye, 3 eyes, horns, fangs, ears!)
            for org in arch.organs:
                j_ids = [jnames.index(n) for n in org.joint_names if n in jnames]
                if not j_ids:
                    continue
                if org.kind == "eyeball":
                    f_ax = np.asarray(org.front_axis, dtype=np.float32)
                    f_ax = f_ax / (float(np.linalg.norm(f_ax)) + 1e-8)
                    sclera = np.asarray(org.color_rgb or [0.96, 0.94, 0.87], dtype=np.float32)
                    iris = np.asarray(org.iris_rgb or [0.88, 0.38, 0.10], dtype=np.float32)
                    for ei in j_ids:
                        emask = sw[:, ei] > 0.5
                        if not np.any(emask):
                            continue
                        pts = v0[emask]
                        r_est = max(0.5 * float(np.median(pts.max(axis=0) - pts.min(axis=0))), 0.010)
                        proj = pts @ f_ax
                        front_pole = pts[int(np.argmax(proj))]
                        rel = pts - front_pole[None, :]
                        d_perp = np.linalg.norm(rel - (rel @ f_ax)[:, None] * f_ax[None, :], axis=1)
                        is_front = proj > (float(proj.max()) - r_est * 0.55)
                        ecols = np.tile(sclera[None, :], (len(pts), 1))
                        ecols[is_front & (d_perp < r_est * 0.46)] = iris
                        # Dramatic dark pupil in center of monster iris
                        ecols[is_front & (d_perp < r_est * 0.22)] = np.array([0.05, 0.04, 0.05], dtype=np.float32)
                        cols[emask] = ecols
                elif org.kind == "horn" and org.color_rgb is not None:
                    hmask = sw[:, j_ids].sum(axis=1) > 0.45
                    cols[hmask] = np.asarray(org.color_rgb, dtype=np.float32)
                elif org.kind == "fang" and org.color_rgb is not None:
                    # Fangs are rigid jaw islands near outer lower lip corners (y > -0.06, |x| > 0.022, z > 0.095)
                    fmask = (sw[:, j_ids].sum(axis=1) > 0.98) & (v0[:, 2] > 0.092) & (np.abs(v0[:, 0]) > 0.020)
                    cols[fmask] = np.asarray(org.color_rgb, dtype=np.float32)
            return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")
        raise HTTPException(404, f"Domain '{domain}' not loaded")

    # ---- Fast Binary Body endpoints (<3 ms!) ----
    @app.post("/api/body/semantics")
    def body_semantics(req: BodySemanticsRequest) -> Response:
        editor.set_body_semantics(req.semantics)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"]})

    @app.post("/api/body/global")
    def body_global(req: BodyGlobalRequest) -> Response:
        for i, sig in enumerate(req.global_sigmas[: editor.body_model.num_global_modes]):
            editor.set_body_global_slider(i, sig)
        editor.body_state.uniform_scale = float(req.uniform_scale)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"]})

    @app.post("/api/body/regional")
    def body_regional(req: BodyRegionalRequest) -> Response:
        if req.push_undo:
            editor.push_body_undo()
        for i, sig in enumerate(req.mode_sigmas, req.mode_offset):
            editor.set_body_regional_slider(req.region_name, i, sig, symmetric=req.symmetric)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"], "region_controls": body_region_controls()})

    @app.post("/api/body/regional_joint")
    def body_regional_joint(req: BodyRegionalRequest) -> Response:
        if req.push_undo:
            editor.push_body_undo()
        for i, sig in enumerate(req.mode_sigmas, req.mode_offset):
            editor.set_body_regional_joint_slider(req.region_name, i, sig, symmetric=req.symmetric)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"], "region_controls": body_region_controls()})

    @app.post("/api/body/attribute")
    def body_attribute(req: BodyAttributeRequest) -> Response:
        editor.set_body_attribute(req.attribute)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"], "attribute": editor.body_state.body_attribute})

    @app.post("/api/body/reset")
    def body_reset() -> Response:
        editor.push_body_undo()
        editor.body_state = editor.body_model.create_state()
        ev = editor.evaluate_body_fast(evaluate_pose=False)
        return _pack_mesh_binary(
            ev["vertices"], ev["world_joints"],
            {
                "region_controls": body_region_controls(),
                "measurements": ev["measurements"],
                "fitted_measurements": ev["measurements"],
                "sculpt_ext": editor.body_state.sculpt_ext.to_dict(),
                "variable_ranges": editor.get_body_variable_ranges(scale_by_height=True, unlock=False),
            },
        )

    @app.post("/api/body/skeleton_proportions")
    def body_skel_props(req: BodySkeletonPropRequest) -> Response:
        editor.set_body_skeleton_proportions(req.proportions)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"]})

    @app.post("/api/body/skin_modes")
    def body_skin_modes(req: BodySkinModeRequest) -> Response:
        editor.set_body_skin_mode_deltas(req.skin_mode_deltas)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"]})

    @app.post("/api/body/pose")
    def body_pose(req: BodyPoseRigRequest) -> Response:
        import torch
        from ..core.skinning import euler_xyz_to_matrix, forward_kinematics, matrix_to_euler_xyz

        bm = editor.body_model
        skel = bm.archetype.skeleton
        names = skel.joint_names
        rot = np.zeros((skel.num_joints, 3), dtype=np.float32)
        # Convert intuitive world-axis slider angles into each joint's MetaHuman oriented local X/Y/Z frame:
        #   R_local_delta = R_world_rest[j]^T @ R_world_delta @ R_world_rest[j]
        R_rest_w = forward_kinematics(
            torch.tensor(skel.rest_local_translations, dtype=torch.float32),
            torch.tensor(skel.rest_local_rotations_xyz, dtype=torch.float32),
            skel.parent_indices,
        )[:, :3, :3].numpy()

        def set_j(cands: List[str], axis: int, val: float) -> None:
            if abs(float(val)) < 1e-6:
                return
            for c in cands:
                if c in names:
                    ji = names.index(c)
                    w_eul = np.zeros(3, dtype=np.float32)
                    w_eul[axis] = float(val)
                    Rw = euler_xyz_to_matrix(torch.tensor(w_eul, dtype=torch.float32)).numpy()
                    Rl = R_rest_w[ji].T @ Rw @ R_rest_w[ji]
                    rot[ji] = matrix_to_euler_xyz(torch.tensor(Rl, dtype=torch.float32)).numpy()
                    return

        up, forward, sign = (2, 1, -1) if bm.archetype.up_axis == "Z" else (1, 2, 1)
        set_j(["upperarm01.L", "upperarm_l", "l_uparm", "l_shoulder"], forward, sign*req.arm_l_raise)
        set_j(["upperarm01.R", "upperarm_r", "r_uparm", "r_shoulder"], forward, -sign*req.arm_r_raise)
        set_j(["lowerarm01.L", "lowerarm_l", "l_lowarm", "l_elbow"], up, req.elbow_l_bend)
        set_j(["upperleg01.L", "thigh_l", "l_upleg", "l_thigh"], 0, -req.leg_l_raise)
        set_j(["spine03", "spine_02", "c_spine2", "spine"], up, req.spine_twist)

        editor.body_state.pose_rotations_xyz = rot if float(np.abs(rot).max()) > 1e-4 else None
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {"measurements": ev["measurements"]})

    @app.get("/api/body/bone_axes")
    def body_bone_axes():
        """Return live world-space bone origins & RGB local axes (X=red along bone, Y=green, Z=blue)."""
        ev = editor.evaluate_body(evaluate_pose=True)
        wm = ev["world_matrices"]  # (J, 4, 4)
        origins = ev["world_joints"].astype(np.float32)
        rots = wm[:, :3, :3].astype(np.float32)
        return {
            "joint_names": editor.body_model.archetype.skeleton.joint_names,
            "origins": np.round(origins, 4).tolist(),
            "axis_x": np.round(rots[:, :, 0], 4).tolist(),
            "axis_y": np.round(rots[:, :, 1], 4).tolist(),
            "axis_z": np.round(rots[:, :, 2], 4).tolist(),
        }

    @app.post("/api/body/measurements")
    def body_measurements(req: BodyMeasurementRequest) -> Response:
        if req.push_undo:
            editor.push_body_undo()
        if req.fat_mode:
            editor.set_body_fat_mode(req.fat_mode)
        if req.targets:
            editor.set_body_measurement_targets(
                req.targets,
                solve=True,
                replace=req.replace,
                steps=max(1, min(int(req.steps), 5)),
                return_measurements=False,
            )
        else:
            editor.body_state.measurement_targets = {}
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        meta = {
            "region_controls": body_region_controls(),
            "measurements": ev["measurements"],
            "fitted_measurements": editor.get_body_fitted_measurements(),
            "variable_ranges": editor.get_body_variable_ranges(
                scale_by_height=req.scale_by_height, unlock=req.unlock_ranges
            ),
        }
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], meta)

    @app.post("/api/body/sculpt_ext")
    def body_sculpt_ext(req: BodySculptExtRequest) -> Response:
        if req.push_undo:
            editor.push_body_undo()
        editor.set_body_sculpt_extensions(req.values)
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        meta = {
            "measurements": ev["measurements"],
            "fitted_measurements": editor.get_body_fitted_measurements(),
            "sculpt_ext": editor.body_state.sculpt_ext.to_dict(),
            "variable_ranges": editor.get_body_variable_ranges(
                scale_by_height=req.scale_by_height, unlock=req.unlock_ranges
            ),
        }
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], meta)

    @app.post("/api/body/blend_circle")
    def body_blend_circle(req: BodyBlendCircleRequest) -> Response:
        if req.push_undo:
            editor.push_body_undo()
        w0, w1, w2 = editor.blend_body_circle(
            req.x, req.y, region=req.region, attribute=req.attribute, symmetric=req.symmetric
        )
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        meta = {
            "region_controls": body_region_controls(),
            "measurements": ev["measurements"],
            "fitted_measurements": editor.get_body_fitted_measurements(),
            "variable_ranges": editor.get_body_variable_ranges(scale_by_height=True, unlock=False),
            "weights": [round(w0, 3), round(w1, 3), round(w2, 3)],
        }
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], meta)

    @app.post("/api/body/undo")
    def body_undo() -> Response:
        ok = editor.undo_body()
        ev = editor.evaluate_body_fast(evaluate_pose=True)
        meta = {
            "undone": ok,
            "region_controls": body_region_controls(),
            "measurements": ev["measurements"],
            "fitted_measurements": editor.get_body_fitted_measurements(),
            "sculpt_ext": editor.body_state.sculpt_ext.to_dict(),
            "pinned_targets": dict(editor.body_state.measurement_targets),
            "variable_ranges": editor.get_body_variable_ranges(scale_by_height=True, unlock=False),
        }
        return _pack_mesh_binary(ev["vertices"], ev["world_joints"], meta)

    @app.get("/api/body/survey")
    def body_survey() -> Dict:
        return {"aist_survey": editor.get_body_aist_survey()}

    @app.get("/api/body/measurements.csv")
    def body_measurements_csv(scale_by_height: bool = True, unlock: bool = False) -> Response:
        csv_text = editor.export_body_measurements_csv(scale_by_height=scale_by_height, unlock=unlock)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="openhuman_body_measurements.csv"'},
        )

    @app.get("/api/body/pick_region/{vertex_idx}")
    def body_pick_region(vertex_idx: int) -> Dict:
        reg = editor.pick_body_region_at_vertex(vertex_idx)
        # Map region -> relevant measurements whose solve_regions include this region
        bm = editor.body_model
        rel_meas = [
            m.name for m in bm.archetype.measurements
            if reg in m.solve_regions or f"joint_{reg}" in m.solve_regions
        ]
        return {"region": reg, "measurements": rel_meas}

    @app.post("/api/body/measurements/register")
    def body_register_measurement(req: CustomMeasurementRequest) -> Dict:
        bm = editor.body_model
        if bm is None:
            raise HTTPException(404, "BodyModel not loaded")
        v_ids = list(req.vertex_indices)
        if req.kind.lower() == "circumference" and not v_ids and req.slice_y_ratio is not None:
            from ..datasets.anny_body import _extract_contour_ring
            v0 = bm.archetype.vertices
            y_min, y_max = float(v0[:, 1].min()), float(v0[:, 1].max())
            y_t = y_min + float(np.clip(req.slice_y_ratio, 0.05, 0.95)) * (y_max - y_min)
            v_ids = _extract_contour_ring(v0, 0.0, y_t, band_y=0.016, max_rad_x=0.25)
        spec = MeasurementContourSpec(
            name=req.name,
            kind=req.kind,
            vertex_indices=v_ids,
            axis=req.axis,
            solve_stage=req.solve_stage,
            solve_regions=list(req.solve_regions),
            category="Custom",
        )
        bm.register_measurement(spec)
        ev = editor.evaluate_body_fast(evaluate_pose=False)
        return {
            "status": "ok",
            "measurements": ev["measurements"],
            "measurement_specs": [m.to_dict() for m in bm.archetype.measurements],
        }

    @app.get("/api/body/skin_heatmap/{joint_idx}")
    def body_skin_heatmap(joint_idx: int) -> Response:
        bm = editor.body_model
        sw = bm.predict_skin_weights(editor.body_state.global_coeffs, editor.body_state.skin_mode_deltas)
        if joint_idx < 0 or joint_idx >= sw.shape[1]:
            raise HTTPException(400, "Invalid joint index")
        w = np.ascontiguousarray(sw[:, joint_idx], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    @app.get("/api/body/region_colors/all")
    def body_region_colors_all() -> Response:
        bm = editor.body_model
        V = bm.archetype.num_vertices
        names, W_norm = _build_region_weight_matrix(V, bm.archetype.regions)
        pal = np.stack([_hex_to_rgb01(REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)]) for i in range(len(names))], axis=0)
        cols = W_norm.T @ pal  # (V, 3) smooth partition-of-unity blend!
        cov = W_norm.sum(axis=0, keepdims=True).T
        cols = np.where(cov > 1e-5, cols, np.array([[0.32, 0.36, 0.44]], dtype=np.float32))
        return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/api/body/region_weights/{region_name}")
    def body_region_weights(region_name: str) -> Response:
        bm = editor.body_model
        V = bm.archetype.num_vertices
        names, W_norm = _build_region_weight_matrix(V, bm.archetype.regions)
        if region_name not in names:
            raise HTTPException(404, f"Unknown body region '{region_name}'")
        w = np.ascontiguousarray(W_norm[names.index(region_name)], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    # ---- Fast Binary Face endpoints (<3 ms, strict Sculpt vs Animation separation + Teeth!) ----
    @app.post("/api/face/mode")
    def face_mode(req: FaceModeRequest) -> Response:
        if req.mode == "sculpt":
            editor.reset_face_animation()
        fev = editor.evaluate_face(with_expressions=(req.mode == "animate"), include_teeth=True)
        return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {"animated_maps": fev["animated_maps"].tolist()})

    @app.post("/api/face/semantics")
    def face_semantics(req: FaceSemanticsRequest) -> Response:
        editor.set_face_semantics(req.semantics)
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {"region_controls": face_region_controls(), "landmarks": editor.get_face_landmarks(), "animated_maps": fev["animated_maps"].tolist()})

    @app.post("/api/face/patch")
    def face_patch(req: FaceRegionRequest) -> Response:
        pm = editor.face_package.patch_model
        if req.patch_name not in pm.patch_names:
            raise HTTPException(404, f"Unknown face patch '{req.patch_name}'")
        patch = pm.patches[pm.patch_names.index(req.patch_name)]
        if req.mode_offset + len(req.mode_sigmas) > len(patch.pca_stds):
            raise HTTPException(422, "Invalid patch mode index")
        if req.push_undo:
            editor.push_face_undo()
        if req.scale is not None:
            editor.scale_face_gizmo(req.patch_name, req.scale, req.symmetric)
        if req.translation is not None:
            editor.set_face_gizmo_translation(req.patch_name, req.translation, req.symmetric)
        if req.rotation_deg is not None:
            editor.set_face_gizmo_rotation(req.patch_name, req.rotation_deg, req.symmetric)
        for i, sig in enumerate(req.mode_sigmas, req.mode_offset):
            editor.set_face_patch_slider(req.patch_name, i, sig, req.symmetric)
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {
            "animated_maps": fev["animated_maps"].tolist(),
            "landmarks": editor.get_face_landmarks(),
            "region_controls": face_region_controls(),
        })

    @app.post("/api/face/teeth")
    def face_teeth(req: FaceTeethRequest) -> Response:
        editor.set_face_teeth(req.properties, preview_jaw_open=req.preview_jaw_open)
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {"animated_maps": fev["animated_maps"].tolist()})

    @app.post("/api/face/reset_sculpt")
    def face_reset_sculpt() -> Response:
        editor.push_face_undo()
        editor.face_state = editor.face_package.patch_model.create_state()
        editor.teeth_props = editor.teeth_props.__class__()
        editor.face_pinned_landmarks.clear()
        editor.clear_face_precision()
        editor.reset_face_animation()
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"animated_maps": fev["animated_maps"].tolist(), "region_controls": face_region_controls(), "landmarks": editor.get_face_landmarks()},
        )

    @app.get("/api/face/landmarks")
    def face_landmarks() -> Dict:
        return {"landmarks": editor.get_face_landmarks(), "pinned": sorted(editor.face_pinned_landmarks)}

    @app.post("/api/face/landmark_drag")
    def face_landmark_drag(req: FaceLandmarkDragRequest) -> Response:
        if req.push_undo:
            editor.push_face_undo()
        editor.drag_face_landmark(
            landmark_id=req.landmark_id,
            delta_xyz_m=req.delta_xyz,
            mode=req.mode,
            symmetric=req.symmetric,
            regularization=req.regularization,
            radius_mm=req.radius_mm,
        )
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"animated_maps": fev["animated_maps"].tolist(), "region_controls": face_region_controls(), "landmarks": editor.get_face_landmarks()},
        )

    @app.post("/api/face/landmark_pin")
    def face_landmark_pin(req: FaceLandmarkPinRequest) -> Dict:
        pins = editor.toggle_face_landmark_pin(req.landmark_id, symmetric=req.symmetric)
        return {"pinned": pins, "landmarks": editor.get_face_landmarks()}

    @app.post("/api/face/smooth")
    def face_smooth(req: FaceSmoothRequest) -> Response:
        if req.push_undo:
            editor.push_face_undo()
        editor.set_face_surface_smooth(req.strength)
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"animated_maps": fev["animated_maps"].tolist(), "landmarks": editor.get_face_landmarks()},
        )

    @app.post("/api/face/clear_precision")
    def face_clear_precision() -> Response:
        editor.push_face_undo()
        editor.clear_face_precision()
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"animated_maps": fev["animated_maps"].tolist(), "landmarks": editor.get_face_landmarks()},
        )

    @app.post("/api/face/blend_circle")
    def face_blend_circle(req: FaceBlendCircleRequest) -> Response:
        if req.push_undo:
            editor.push_face_undo()
        w0, w1, w2 = editor.blend_face_circle(
            req.x, req.y, patch_name=req.patch_name, blend_mode=req.blend_mode, symmetric=req.symmetric
        )
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {
                "animated_maps": fev["animated_maps"].tolist(),
                "region_controls": face_region_controls(), "landmarks": editor.get_face_landmarks(),
                "weights": [round(w0, 3), round(w1, 3), round(w2, 3)],
            },
        )

    @app.post("/api/face/expression_preset")
    def face_expression_preset(req: FaceExpressionPresetRequest) -> Response:
        curves = editor.apply_face_expression_preset(req.preset)
        fev = editor.evaluate_face(with_expressions=True, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"animated_maps": fev["animated_maps"].tolist(), "curves": curves},
        )

    @app.post("/api/face/undo")
    def face_undo() -> Response:
        ok = editor.undo_face()
        fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
        return _pack_mesh_binary(
            fev["vertices"], fev["world_joints"],
            {"undone": ok, "animated_maps": fev["animated_maps"].tolist(), "region_controls": face_region_controls(), "landmarks": editor.get_face_landmarks()},
        )

    @app.post("/api/face/curves")
    def face_curves(req: FaceCurvesRequest) -> Response:
        editor.teeth_preview_jaw_open = 0.0
        editor.set_face_expression_curves(req.curves)
        if req.joint_gain is not None:
            editor.face_joint_gain = float(req.joint_gain)
        if req.bs_gain is not None:
            editor.face_bs_gain = float(req.bs_gain)
        if req.psd_gain is not None:
            editor.face_psd_gain = float(req.psd_gain)
        if req.region_gains is not None and req.region_gains != editor.face_region_expr_gains:
            editor.set_face_expression_region_gains(req.region_gains)
        if req.skin_mode_deltas is not None:
            new_arr = np.asarray(req.skin_mode_deltas, dtype=np.float32)
            old_arr = editor.face_skin_mode_deltas
            if old_arr is None or not np.allclose(old_arr[: len(new_arr)], new_arr, atol=1e-5):
                editor.set_face_skin_mode_deltas(req.skin_mode_deltas)
        fev = editor.evaluate_face(with_expressions=True, include_teeth=True)
        return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {"animated_maps": fev["animated_maps"].tolist()})

    @app.get("/api/face/skin_heatmap/{joint_idx}")
    def face_skin_heatmap(joint_idx: int) -> Response:
        sw = editor.face_package.predict_face_skin_weights(editor.face_state, editor.face_skin_mode_deltas)
        if joint_idx < 0 or joint_idx >= sw.shape[1]:
            raise HTTPException(400, "Invalid joint index")
        w = np.ascontiguousarray(sw[:, joint_idx], dtype=np.float32)
        if editor._teeth_base:
            n_t = len(editor._teeth_base["teeth_upper"][0]) + len(editor._teeth_base["teeth_lower"][0])
            w = np.concatenate([w, np.zeros(n_t, dtype=np.float32)])
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    # ---- Fast Binary Non-Humanoid / Creature endpoints (shares PatchBlendModel + OpenRigLogic + CurveRetargeter) ----
    @app.post("/api/creature/mode")
    def creature_mode(req: FaceModeRequest) -> Response:
        if req.mode == "sculpt":
            editor.reset_creature_animation()
        cev = editor.evaluate_creature(with_expressions=(req.mode == "animate"))
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/bone_proportions")
    def creature_bone_props(req: CreatureBonePropRequest) -> Response:
        editor.set_creature_bone_proportions(req.proportions)
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/patch")
    def creature_patch(req: FacePatchRequest) -> Response:
        editor.set_creature_patch(
            patch_name=req.patch_name,
            scale=req.scale,
            translation=req.translation,
            mode_sigmas=req.mode_sigmas,
            symmetric=req.symmetric,
        )
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/semantics")
    def creature_semantics(req: FaceSemanticsRequest) -> Response:
        editor.set_creature_semantics(req.semantics)
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/reset_sculpt")
    def creature_reset_sculpt() -> Response:
        editor.reset_creature_sculpt()
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/curves")
    def creature_curves(req: FaceCurvesRequest) -> Response:
        editor.set_creature_curves(req.curves)
        if req.joint_gain is not None:
            editor.creature_joint_gain = float(req.joint_gain)
        if req.bs_gain is not None:
            editor.creature_bs_gain = float(req.bs_gain)
        if req.psd_gain is not None:
            editor.creature_psd_gain = float(req.psd_gain)
        cev = editor.evaluate_creature(with_expressions=True)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/retarget_arkit")
    def creature_retarget_arkit(req: CreatureRetargetRequest) -> Response:
        if editor.creature_retargeter is None:
            raise HTTPException(400, "No ARKit->Creature retargeter loaded")
        retargeted = editor.retarget_arkit_to_creature(req.arkit_curves)
        cev = editor.evaluate_creature(with_expressions=True)
        return _pack_mesh_binary(
            cev["vertices"],
            cev["world_joints"],
            {"animated_maps": cev["animated_maps"].tolist(), "retargeted_curves": retargeted},
        )

    @app.get("/api/creature/skin_heatmap/{joint_idx}")
    def creature_skin_heatmap(joint_idx: int) -> Response:
        sw = editor.creature_package.predict_face_skin_weights(editor.creature_state)
        if joint_idx < 0 or joint_idx >= sw.shape[1]:
            raise HTTPException(400, "Invalid joint index")
        w = np.ascontiguousarray(sw[:, joint_idx], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    @app.get("/api/creature/region_colors/all")
    def creature_region_colors_all() -> Response:
        pm = editor.creature_package.patch_model
        V, J, R = pm.num_vertices, pm.num_joints, len(pm.patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(pm.patches):
            vm = p.packed_indices >= J
            W[i, p.packed_indices[vm] - J] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
        pal = np.stack([_hex_to_rgb01(REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)]) for i in range(R)], axis=0)
        cols = W_norm.T @ pal
        cov = W_norm.sum(axis=0, keepdims=True).T
        cols = np.where(cov > 1e-5, cols, np.array([[0.32, 0.36, 0.44]], dtype=np.float32))
        return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/api/creature/region_weights/{patch_name}")
    def creature_region_weights(patch_name: str) -> Response:
        pm = editor.creature_package.patch_model
        if patch_name not in pm.patch_names:
            raise HTTPException(404, f"Unknown creature patch '{patch_name}'")
        V, J, R = pm.num_vertices, pm.num_joints, len(pm.patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(pm.patches):
            vm = p.packed_indices >= J
            W[i, p.packed_indices[vm] - J] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
        w = np.ascontiguousarray(W_norm[pm.patch_names.index(patch_name)], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    def face_region_weights() -> np.ndarray:
        pm = editor.face_package.patch_model
        V = pm.num_vertices
        J = pm.num_joints
        R = len(pm.patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(pm.patches):
            vm = p.packed_indices >= J
            vi = p.packed_indices[vm] - J
            W[i, vi] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        return W / np.maximum(wsum, 1e-6)

    @app.get("/api/face/region_colors/all")
    def face_region_colors_all() -> Response:
        W_norm = face_region_weights()
        R = len(W_norm)
        pal = np.stack([_hex_to_rgb01(REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)]) for i in range(R)], axis=0)
        cols = W_norm.T @ pal  # (V, 3)
        cov = W_norm.sum(axis=0, keepdims=True).T
        cols = np.where(cov > 1e-5, cols, np.array([[0.32, 0.36, 0.44]], dtype=np.float32))
        if editor._teeth_base:
            n_t = len(editor._teeth_base["teeth_upper"][0]) + len(editor._teeth_base["teeth_lower"][0])
            cols = np.concatenate([cols, np.tile(np.array([[0.90, 0.88, 0.84]], dtype=np.float32), (n_t, 1))], axis=0)
        return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/api/face/region_weights/{patch_name}")
    def face_region_weight_map(patch_name: str) -> Response:
        pm = editor.face_package.patch_model
        if patch_name not in pm.patch_names:
            raise HTTPException(404, f"Unknown face patch '{patch_name}'")
        W_norm = face_region_weights()
        w = np.ascontiguousarray(W_norm[pm.patch_names.index(patch_name)], dtype=np.float32)
        if editor._teeth_base:
            n_t = len(editor._teeth_base["teeth_upper"][0]) + len(editor._teeth_base["teeth_lower"][0])
            w = np.concatenate([w, np.zeros(n_t, dtype=np.float32)])
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    # ---- Fast Binary Non-Humanoid / Creature endpoints (shares PatchBlendModel + OpenRigLogic + CurveRetargeter) ----
    @app.post("/api/creature/mode")
    def creature_mode(req: FaceModeRequest) -> Response:
        if req.mode == "sculpt":
            editor.reset_creature_animation()
        cev = editor.evaluate_creature(with_expressions=(req.mode == "animate"))
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/bone_proportions")
    def creature_bone_props(req: CreatureBonePropRequest) -> Response:
        editor.set_creature_bone_proportions(req.proportions)
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/patch")
    def creature_patch(req: FacePatchRequest) -> Response:
        editor.set_creature_patch(
            patch_name=req.patch_name,
            scale=req.scale,
            translation=req.translation,
            mode_sigmas=req.mode_sigmas,
            symmetric=req.symmetric,
        )
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/semantics")
    def creature_semantics(req: FaceSemanticsRequest) -> Response:
        editor.set_creature_semantics(req.semantics)
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/reset_sculpt")
    def creature_reset_sculpt() -> Response:
        editor.reset_creature_sculpt()
        cev = editor.evaluate_creature(with_expressions=False)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/curves")
    def creature_curves(req: FaceCurvesRequest) -> Response:
        editor.set_creature_curves(req.curves)
        if req.joint_gain is not None:
            editor.creature_joint_gain = float(req.joint_gain)
        if req.bs_gain is not None:
            editor.creature_bs_gain = float(req.bs_gain)
        if req.psd_gain is not None:
            editor.creature_psd_gain = float(req.psd_gain)
        cev = editor.evaluate_creature(with_expressions=True)
        return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {"animated_maps": cev["animated_maps"].tolist()})

    @app.post("/api/creature/retarget_arkit")
    def creature_retarget_arkit(req: CreatureRetargetRequest) -> Response:
        if editor.creature_retargeter is None:
            raise HTTPException(400, "No ARKit->Creature retargeter loaded")
        retargeted = editor.retarget_arkit_to_creature(req.arkit_curves)
        cev = editor.evaluate_creature(with_expressions=True)
        return _pack_mesh_binary(
            cev["vertices"],
            cev["world_joints"],
            {"animated_maps": cev["animated_maps"].tolist(), "retargeted_curves": retargeted},
        )

    @app.get("/api/creature/skin_heatmap/{joint_idx}")
    def creature_skin_heatmap(joint_idx: int) -> Response:
        sw = editor.creature_package.predict_face_skin_weights(editor.creature_state)
        if joint_idx < 0 or joint_idx >= sw.shape[1]:
            raise HTTPException(400, "Invalid joint index")
        w = np.ascontiguousarray(sw[:, joint_idx], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    @app.get("/api/creature/region_colors/all")
    def creature_region_colors_all() -> Response:
        pm = editor.creature_package.patch_model
        V, J, R = pm.num_vertices, pm.num_joints, len(pm.patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(pm.patches):
            vm = p.packed_indices >= J
            W[i, p.packed_indices[vm] - J] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
        pal = np.stack([_hex_to_rgb01(REGION_PALETTE_HEX[i % len(REGION_PALETTE_HEX)]) for i in range(R)], axis=0)
        cols = W_norm.T @ pal
        cov = W_norm.sum(axis=0, keepdims=True).T
        cols = np.where(cov > 1e-5, cols, np.array([[0.32, 0.36, 0.44]], dtype=np.float32))
        return Response(content=np.ascontiguousarray(cols, dtype=np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/api/creature/region_weights/{patch_name}")
    def creature_region_weights(patch_name: str) -> Response:
        pm = editor.creature_package.patch_model
        if patch_name not in pm.patch_names:
            raise HTTPException(404, f"Unknown creature patch '{patch_name}'")
        V, J, R = pm.num_vertices, pm.num_joints, len(pm.patches)
        W = np.zeros((R, V), dtype=np.float32)
        for i, p in enumerate(pm.patches):
            vm = p.packed_indices >= J
            W[i, p.packed_indices[vm] - J] = np.maximum(p.blend_weights[vm].astype(np.float32), 0.0)
        wsum = W.sum(axis=0, keepdims=True)
        W_norm = np.where(wsum > 1e-6, W / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
        w = np.ascontiguousarray(W_norm[pm.patch_names.index(patch_name)], dtype=np.float32)
        return Response(content=w.tobytes(), media_type="application/octet-stream")

    # ---- Upload Mesh Conform ----
    @app.post("/api/conform/{domain}")
    async def conform_upload(domain: str, file: UploadFile = File(...)) -> Response:
        suffix = Path(file.filename or "mesh.obj").suffix or ".obj"
        raw = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            loaded = trimesh.load(str(tmp_path), force="mesh", process=False)
            verts = np.asarray(loaded.vertices, dtype=np.float32)
            faces = np.asarray(loaded.faces, dtype=np.int32) if hasattr(loaded, "faces") else None
        finally:
            tmp_path.unlink(missing_ok=True)

        if domain == "body":
            rep = editor.conform_body(verts, target_faces=faces, config=BodyConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15))
            ev = editor.evaluate_body_fast(evaluate_pose=False)
            return _pack_mesh_binary(ev["vertices"], ev["world_joints"], {
                "measurements": ev["measurements"],
                "report": {"initial_mm": rep.initial_rmse_mm, "parametric_mm": rep.parametric_rmse_mm, "final_mm": rep.final_rmse_mm},
            })
        if domain == "face":
            rep = editor.conform_face(verts, target_faces=faces, config=FaceConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15))
            fev = editor.evaluate_face(with_expressions=False, include_teeth=True)
            return _pack_mesh_binary(fev["vertices"], fev["world_joints"], {
                "animated_maps": fev["animated_maps"].tolist(),
                "report": {"initial_mm": rep.initial_rmse_mm, "parametric_mm": rep.parametric_rmse_mm, "final_mm": rep.final_rmse_mm},
            })
        if domain == "creature":
            rep = editor.conform_creature(verts, target_faces=faces, config=FaceConformConfig(icp_outer_iters=5, icp_inner_steps=15, refine_outer_iters=3, refine_inner_steps=15))
            cev = editor.evaluate_creature(with_expressions=False)
            return _pack_mesh_binary(cev["vertices"], cev["world_joints"], {
                "animated_maps": cev["animated_maps"].tolist(),
                "report": {"initial_mm": rep.initial_rmse_mm, "parametric_mm": rep.parametric_rmse_mm, "final_mm": rep.final_rmse_mm},
            })
        raise HTTPException(400, f"Invalid domain {domain}")

    # ---- Regenerate & Export ----
    @app.post("/api/export/{domain}")
    def regenerate_and_export(domain: str) -> Dict:
        export_dir.mkdir(parents=True, exist_ok=True)
        if domain == "creature" and editor.creature_package is not None:
            crig, cacc = editor.creature_package.regenerate_face_rig(editor.creature_state, apply_deformation_transfer_for_deltas=False)
            char_c = RegeneratedCharacter(name="studio_creature_cyclops", face_rig=crig, face_accessories=cacc)
            export_openrig_bundle(char_c, export_dir / "studio_creature_cyclops.openrig")
            glb = export_glb(crig, export_dir / "studio_creature_cyclops.glb", bake_morph_targets=True, max_morph_targets=24)
            return {"status": "ok", "glb": str(glb), "download_url": "/api/download/studio_creature_cyclops.glb"}
        char = RigRegenerator.regenerate(
            name="studio_v2_character",
            body_model=editor.body_model,
            body_state=editor.body_state,
            face_package=editor.face_package,
            face_state=editor.face_state,
            use_deformation_transfer=False,
        )
        export_openrig_bundle(char, export_dir / "studio_v2_character.openrig")
        if domain == "body" and char.body_rig is not None:
            glb = export_glb(char.body_rig, export_dir / "studio_v2_body.glb", bake_morph_targets=False)
            return {"status": "ok", "glb": str(glb), "download_url": "/api/download/studio_v2_body.glb"}
        if domain == "face" and char.face_rig is not None:
            glb = export_glb(char.face_rig, export_dir / "studio_v2_face.glb", bake_morph_targets=True, max_morph_targets=52)
            return {"status": "ok", "glb": str(glb), "download_url": "/api/download/studio_v2_face.glb"}
        raise HTTPException(400, f"Cannot export domain '{domain}'")

    @app.get("/api/download/{filename}")
    def download_file(filename: str):
        p = export_dir / Path(filename).name
        if not p.exists():
            raise HTTPException(404, "File not found")
        return FileResponse(str(p), filename=p.name, media_type="model/gltf-binary")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch OpenHumanStudio v3 Dual-Track 3D Studio")
    parser.add_argument("--metacha-dir", type=Path, default=Path("outputs/metacha"))
    parser.add_argument("--body-model", type=str)
    parser.add_argument("--face-model", type=str)
    parser.add_argument("--creature-model", type=str)
    parser.add_argument("--export-dir", type=str, default="outputs/studio_exports")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    explicit = any(x is not None for x in (args.body_model, args.face_model, args.creature_model))
    if args.body_model is None:
        args.body_model = "outputs/industrial_v2/models/body_model"
    if args.face_model is None:
        args.face_model = "outputs/industrial_v2/models/face_package"
    if args.creature_model is None:
        args.creature_model = "outputs/industrial_v2/models/creature_cyclops"
    body_model = BodyModel.load(args.body_model) if (args.body_model and Path(args.body_model).exists()) else None
    face_pkg = TrainedFacePackage.load(args.face_model) if (args.face_model and Path(args.face_model).exists()) else None
    creature_pkg = None
    creature_ret = None
    if args.creature_model and Path(args.creature_model).exists():
        creature_pkg = TrainedFacePackage.load(args.creature_model)
        ret_p = Path(args.creature_model) / "arkit_to_cyclops_retargeter.pt"
        if ret_p.exists():
            creature_ret = CurveRetargeter.load(ret_p)
    editor = CharacterEditor(
        body_model=body_model,
        face_package=face_pkg,
        creature_package=creature_pkg,
        creature_retargeter=creature_ret,
    )
    app = create_app(editor, Path(args.export_dir), metacha_dir=None if explicit else args.metacha_dir)
    # Replace the local Studio listener only after the new models have loaded.
    if args.host == "127.0.0.1" and args.port == 8080:
        for conn in psutil.net_connections(kind="tcp4"):
            if conn.status != psutil.CONN_LISTEN or conn.laddr.port != args.port:
                continue
            if conn.laddr.ip not in (args.host, "0.0.0.0") or not conn.pid:
                continue
            try:
                previous = psutil.Process(conn.pid)
                print(f"Releasing {args.host}:{args.port} from PID {previous.pid}")
                previous.terminate()
                previous.wait(timeout=5)
            except psutil.NoSuchProcess:
                continue
    print(f"[OpenHumanStudio v3 Dual-Track — 60 FPS Binary] Open http://{args.host}:{args.port} in your browser.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
