"""Stateless, paired MetaCha endpoints for the Studio."""
from base64 import b64encode
from functools import lru_cache
import json
from pathlib import Path
import re
from threading import RLock

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ..calibration.identity import eye_components
from ..rigger.neutral import NeutralEditor


def encode(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def regions(arch):
    return [dict(name=r.name, peer=r.symmetric_partner, ids=encode(r.vertex_indices, "<u4"),
                 w=encode(r.weights, "<f4")) for r in arch.regions]


class NeutralEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str = "mean"
    symmetric: bool = True
    values: dict[str, FiniteFloat] = Field(default_factory=dict)


def discover(directory):
    profiles = {}
    for item in sorted(Path(directory).glob("*/models/editor.json")):
        key = item.parents[1].name
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key):
            continue
        info = json.loads(item.read_text(encoding="utf8"))
        if "bounds" in info:
            profiles[key] = (item.parent, info["kind"])
    return dict(sorted(profiles.items(), key=lambda pair: (pair[1][1] != "humanoid", pair[0] != "anny")))


def describe(model):
    a, h = model.body.archetype, model.face.archetype
    sk = a.skeleton
    eyes = eye_components(a)
    spheres = [np.unique(a.faces[eyes == i]).tolist() for i in np.unique(eyes) if i]
    surfaces = []
    if "orbit_l" in h.landmarks and "orbit_r" in h.landmarks:
        from ..calibration.smal_eyes import eye_rows
        surfaces = [h.body_vertex_indices[h.landmarks[k] + eye_rows()].tolist() for k in ("orbit_l", "orbit_r")]
    measures = [dict(name=m.name, group=m.category, kind=m.kind, axis=m.axis, ids=m.vertex_indices,
                     edges=m.edge_samples, triangles=m.triangle_samples) for m in a.measurements]
    return dict(kind=a.character_type, size=model.size, limits=model.limits, measures=measures,
                faces=encode(a.faces, "<u4"), body=regions(a), face=regions(h),
                head=encode(h.body_vertex_indices, "<u4"), poles=h.landmarks,
                spheres=spheres, surfaces=surfaces, parents=sk.parent_indices,
                headJoints=[sk.joint_index(name) for name in h.skeleton.joint_names],
                core=sk.core_joint_indices, dependent=sk.dependent_joint_indices,
                defaults={k: dict(v["measurements"]) for k, v in model.baselines.items()})


def metacha_routes(profiles, pack):
    router = APIRouter(prefix="/api/metacha")
    locks = {key: RLock() for key in profiles}

    @lru_cache(maxsize=4)
    def get(key):
        return NeutralEditor(profiles[key][0])

    def lock(key):
        if key not in profiles:
            raise HTTPException(404, "未找到这个模型")
        return locks[key]

    @router.get("")
    def catalog():
        return dict(default=next(iter(profiles)),
                    profiles=[dict(id=key, kind=kind) for key, (_, kind) in profiles.items()])

    @router.get("/{key}")
    def topology(key: str):
        with lock(key):
            return describe(get(key))

    @router.post("/{key}/edit")
    def edit(key: str, request: NeutralEdit):
        with lock(key):
            model = get(key)
            p, values = request.preset, request.values
            if p not in model.presets:
                raise HTTPException(422, "未找到这个预设")
            baseline = model.baselines[p]["measurements"]
            height = baseline.get(model.size, 1.)
            factor = values.get(f"measure/{model.size}", height) / height
            for name, value in values.items():
                if name not in model.limits[p]:
                    raise HTTPException(422, f"未知参数 {name}")
                if request.symmetric and model.peer(name) in values:
                    raise HTTPException(422, "开启镜像时同一对分区只需输入一侧")
                lo, hi = model.limits[p][name]
                if name.startswith("measure/") and name[8:] != model.size and model.specs[name[8:]].kind != "semantic":
                    lo, hi = min(lo, lo*factor), max(hi, hi*factor)
                if not lo-1.e-6 <= value <= hi+1.e-6:
                    raise HTTPException(422, f"{name} 超出标定范围")
            result = model.evaluate(p, values, request.symmetric)
            q = model.quality(p, result, values)
            if not model.valid(q):
                reason = "测量目标无法同时满足" if q["max_error_mm"] > 1. or q["semantic_error"] > .002 else "组合形变超出几何安全范围"
                raise HTTPException(422, reason)
            return pack(result["vertices"], result["world_joints"], dict(
                measures={k: float(v) for k, v in result["measurements"].items()},
                scale=float(result["scale"]), quality=q))
    return router
