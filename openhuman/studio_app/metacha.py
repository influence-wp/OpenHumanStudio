"""Paired MetaCha previews and the live Studio document shared by the UI and MCP."""
from base64 import b64encode
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
from threading import RLock
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ..calibration.identity import eye_components
from ..rigger.exporters import export_obj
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
        if not item.resolve().is_relative_to(Path(directory).resolve()):
            continue
        try:
            info = json.loads(item.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue  # A training run may still be publishing this profile.
        if isinstance(info, dict) and isinstance(info.get("bounds"), dict) and isinstance(info.get("kind"), str):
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


def control_scale(model, request, name):
    if not name.startswith("measure/") or name[8:] == model.size or model.specs[name[8:]].kind == "semantic":
        return 1.
    height = model.baselines[request.preset]["measurements"].get(model.size, 1.)
    return request.values.get(f"measure/{model.size}", height) / height


def solve(model, request):
    p, values = request.preset, request.values
    if p not in model.presets:
        raise HTTPException(422, "未找到这个预设")
    for name, value in values.items():
        if name not in model.limits[p]:
            raise HTTPException(422, f"未知参数 {name}")
        if request.symmetric and model.peer(name) in values:
            raise HTTPException(422, "开启镜像时同一对分区只需输入一侧")
        if request.symmetric and name.endswith("/x") and not model.peer(name) and value:
            raise HTTPException(422, f"镜像模式下 {name} 位于中线，横移需关闭镜像")
        lo, hi = model.limits[p][name]
        factor = control_scale(model, request, name)
        if not min(lo, lo*factor)-1.e-6 <= value <= max(hi, hi*factor)+1.e-6:
            raise HTTPException(422, f"{name} 超出标定范围")
    result = model.evaluate(p, values, request.symmetric)
    q = model.quality(p, result, values)
    if not model.valid(q):
        reason = "测量目标无法同时满足" if q["max_error_mm"] > 1. or q["semantic_error"] > .002 else "组合形变超出几何安全范围"
        raise HTTPException(422, reason)
    return result, dict(measures={k: float(v) for k, v in result["measurements"].items()},
                        scale=float(result["scale"]), quality=q)


def metacha_routes(profiles, pack, directory=None, export_dir=None):
    router = APIRouter(prefix="/api/metacha")
    lock = RLock()
    cache = OrderedDict()
    active = next(iter(profiles), None)
    revision = generation = uuid4().hex
    params = NeutralEdit()
    result = meta = None

    def remember(key, model):
        cache[key] = model
        cache.move_to_end(key)
        if len(cache) > 4:
            cache.pop(next(k for k in cache if k != active))

    def get(key):
        if key not in profiles:
            raise HTTPException(404, "未找到这个模型")
        if key not in cache:
            remember(key, NeutralEditor(profiles[key][0]))
        cache.move_to_end(key)
        return cache[key]

    def check(expected):
        if expected != revision:
            raise HTTPException(409, "编辑版本已更新，请先回读当前状态")

    def ensure_current():
        nonlocal result, meta
        if active and result is None:
            result, meta = solve(get(active), params)

    def packet(mesh, info):
        return pack(mesh["vertices"], mesh["world_joints"], info)

    @router.get("")
    def catalog():
        with lock:
            return dict(default=next(iter(profiles), None),
                        profiles=[dict(id=key, kind=kind) for key, (_, kind) in profiles.items()])

    @router.get("/live")
    def live(since: str = "", scan: bool = False):
        with lock:
            if since == revision:
                return dict(revision=revision)
            ensure_current()
            state = dict(pid=os.getpid(), revision=revision, generation=generation, profile=active,
                         **catalog(), **params.model_dump())
            if active:
                model = get(active)
                state.update(presets=list(model.presets), quality=meta["quality"],
                             measured={n[8:]: meta["measures"][n[8:]] for n in params.values if n.startswith("measure/")})
            if scan and directory is not None:
                state["available"] = list(discover(directory))
            return state

    @router.get("/live/mesh")
    def current_mesh(revision: str):
        with lock:
            check(revision)
            if not active:
                raise HTTPException(404, "尚未加载模型")
            ensure_current()
            return packet(result, meta)

    @router.post("/live/export")
    def export(revision: str):
        with lock:
            check(revision)
            if not active or export_dir is None:
                raise HTTPException(404, "没有可导出的模型")
            ensure_current()
            token = uuid4().hex
            folder = Path(export_dir).resolve() / ("metacha-" + token)
            obj = export_obj(result["vertices"], get(active).body.archetype.faces, folder / "mesh.obj")
            snapshot = folder / "edit.json"
            snapshot.write_text(json.dumps(dict(profile=active, **params.model_dump()), ensure_ascii=False),
                                encoding="utf8")
            return dict(revision=revision, snapshot=token, mesh=str(obj), parameters=str(snapshot))

    @router.post("/live/restore")
    def restore(snapshot: UUID, revision: str):
        with lock:
            check(revision)
            if export_dir is None:
                raise HTTPException(404, "未配置快照目录")
            root = Path(export_dir).resolve()
            path = (root / ("metacha-" + snapshot.hex) / "edit.json").resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise HTTPException(404, "未找到角色快照")
            try:
                saved = json.loads(path.read_text(encoding="utf8"))
                key = saved.pop("profile")
                if not isinstance(key, str) or saved.keys() != NeutralEdit.model_fields.keys():
                    raise ValueError("缺少快照字段")
                request = NeutralEdit.model_validate(saved)
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                raise HTTPException(422, "角色快照不可读或格式错误") from exc
            return edit(key, request, revision=revision, summary=True)

    @router.post("/{key}/reload")
    def reload_model(key: str, revision: str):
        nonlocal active, generation, result, meta
        with lock:
            check(revision)
            source = (discover(directory) if directory is not None else profiles).get(key)
            if not source:
                raise HTTPException(404, "未找到已完成训练的模型，已保留当前版本")
            request = params if key == active else NeutralEdit()
        # Loading can take seconds. Keep the old document usable and re-check after validation.
        try:
            candidate = NeutralEditor(source[0])
            describe(candidate)
            mesh, info = solve(candidate, request)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f"候选模型加载失败，已保留当前版本。{exc}") from exc
        with lock:
            check(revision)
            profiles[key] = source
            remember(key, candidate)
            if active is None or active == key:
                active = key
                generation = uuid4().hex
                result, meta = mesh, info
            advance()
            return dict(**live(), reloaded=key)

    def advance():
        nonlocal revision
        revision = uuid4().hex
        return revision

    @router.get("/{key}/controls")
    def controls(key: str, preset: str | None = None):
        with lock:
            model = get(key)
            p = preset or (params.preset if key == active else "mean")
            if p not in model.presets:
                raise HTTPException(422, "未找到这个预设")
            current = key == active and p == params.preset
            if current:
                ensure_current()
            edit = params if current else NeutralEdit(preset=p)
            rows = []
            for name, (lo, hi) in model.limits[p].items():
                factor = control_scale(model, edit, name)
                default = model.center(p, name)
                value = edit.values.get(name, default)
                peer = model.peer(name)
                unit = "sigma"
                if name.startswith("measure/"):
                    unit = "fraction" if model.specs[name[8:]].kind == "semantic" else "m"
                    if current:
                        value = meta["measures"][name[8:]]
                elif name.endswith("/scale"):
                    unit = "fraction"
                elif name.endswith(("/x", "/y", "/z")):
                    unit = "m"
                if edit.symmetric and peer in edit.values:
                    value = edit.values[peer] * (-1 if name.endswith("/x") else 1)
                rows.append(dict(key=name, unit=unit, min=min(lo*factor, value), max=max(hi*factor, value),
                                 default=default, value=value, peer=peer))
                if edit.symmetric and name.endswith("/x") and not peer:
                    rows[-1]["locked"] = "横移需关闭镜像"
            return dict(profile=key, preset=p, presets=list(model.presets), revision=revision,
                        symmetric=edit.symmetric, controls=rows)

    @router.get("/{key}")
    def topology(key: str):
        with lock:
            return describe(get(key))

    @router.post("/{key}/edit")
    def edit(key: str, request: NeutralEdit, revision: str | None = None,
             summary: bool = False, preview: bool = False):
        nonlocal active, params, result, meta
        with lock:
            if revision is not None:
                check(revision)
            mesh, info = solve(get(key), request)
            # Existing stateless preview clients never publish to the live document.
            if revision is not None and not preview:
                active, params, result, meta = key, request, mesh, info
                published = advance()
                if summary:
                    return live()
                info = dict(info, revision=published)
            return info if summary else packet(mesh, info)

    return router
