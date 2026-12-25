"""Paired MetaCha previews and the live Studio document shared by the UI and MCP."""
from base64 import b64encode
from collections import OrderedDict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from threading import RLock
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ..calibration.controls import reversed_on_mirror
from ..calibration.identity import eye_components
from ..core.teeth import mouth_field, registered_mouth
from ..rigger.exporters import export_obj
from ..rigger.neutral import NeutralEditor
from .appearance import appearance_controls, appearance_fields, dental_basis, dental_meshes, mouth_frame, surface_maps, validate_appearance


def encode(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def regions(arch):
    return [dict(name=r.name, peer=r.symmetric_partner, ids=encode(r.vertex_indices, "<u4"),
                 w=encode(r.weights, "<f4")) for r in arch.regions]


class Directions(BaseModel):
    keys: list[str] = Field(min_length=1, max_length=3)


class ExpressionSamples(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frames: list[dict[str, FiniteFloat]] = Field(default_factory=list, max_length=48)
    probe: bool = False


class NeutralEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str = "mean"
    symmetric: bool = True
    values: dict[str, FiniteFloat] = Field(default_factory=dict)
    appearance: dict[str, str | FiniteFloat] = Field(default_factory=dict)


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
    energy = {kind: {region: stats["retained"] for region, stats in records.items()}
              for kind, records in model.selection.items()}
    appearance = appearance_controls(model)
    if not (spheres or surfaces):
        appearance.pop("eyes", None)
    return dict(kind=a.character_type, size=model.size, limits=model.limits, measures=measures,
                appearance=appearance, materialHead=encode(h.vertices, "<f4"), materialBody=encode(a.vertices, "<f4"),
                surface=surface_maps(encode) if "teeth" in appearance else None,
                dental=dental_basis(encode) if "teeth" in appearance else None,
                dimensions=model.dimensions, modeMm=model.mode_mm, retained=energy, canPreview=True,
                faces=encode(a.faces, "<u4"), body=regions(a), face=regions(h),
                head=encode(h.body_vertex_indices, "<u4"), poles=h.landmarks, markers=list(marker_rows(model)),
                spheres=spheres, surfaces=surfaces, parents=sk.parent_indices,
                headJoints=[sk.joint_index(name) for name in h.skeleton.joint_names],
                core=sk.core_joint_indices, dependent=sk.dependent_joint_indices,
                defaults={k: dict(v["measurements"]) for k, v in model.baselines.items()})


def control_scale(model, request, name):
    if not name.startswith("measure/") or name[8:] == model.size or model.specs[name[8:]].kind == "semantic":
        return 1.
    height = model.baselines[request.preset]["measurements"].get(model.size, 1.)
    return request.values.get(f"measure/{model.size}", height) / height


def check_appearance(model, request):
    try:
        validate_appearance(model, request.appearance)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def check_keys(model, request):
    check_appearance(model, request)
    p, values = request.preset, request.values
    if p not in model.presets:
        raise HTTPException(422, "未找到这个预设")
    for name, value in values.items():
        if name not in model.limits[p]:
            raise HTTPException(422, f"未知参数 {name}")
        if request.symmetric and model.peer(name) in values:
            raise HTTPException(422, "开启镜像时同一对分区只需输入一侧")
        if request.symmetric and reversed_on_mirror(name) and not model.peer(name) and value:
            raise HTTPException(422, f"镜像模式下 {name} 位于中线，调整此方向需关闭镜像")


def check_request(model, request):
    check_keys(model, request)
    for name, value in request.values.items():
        lo, hi = model.limits[request.preset][name]
        factor = control_scale(model, request, name)
        if not lo*factor-1.e-6 <= value <= hi*factor+1.e-6:
            raise HTTPException(422, f"{name} 超出标定范围")


def validated(model, request):
    p, values = request.preset, request.values
    result = model.evaluate(p, values, request.symmetric)
    q = model.quality(p, result, values)
    return result, dict(measures={k: float(v) for k, v in result["measurements"].items()},
                        scale=float(result["scale"]), quality=q, mouth=mouth_frame(model, result["vertices"], request.appearance))


def reason(q):
    if q["max_error_mm"] > 1. or q["semantic_error"] > .002:
        return "测量约束冲突"
    if q.get("outside_mm", 0.) > .001:
        return "关节将穿出体表"
    if q.get("inverted_bones", 0):
        return "骨段将反向"
    if q["crossings"]:
        return "局部表面将穿插"
    if q["reversed"] or q.get("min_cos", 1.) <= .1:
        return "局部三角面将翻转"
    return "局部拉伸超限"


def solve(model, request):
    check_request(model, request)
    result, info = validated(model, request)
    if not model.valid(info["quality"]):
        raise HTTPException(422, reason(info["quality"]))
    return result, info


def fit_gesture(model, request, previous, base, metadata):
    """Preserve every existing pin and shorten only this gesture along its requested direction."""
    check_keys(model, request)
    try:
        result, info = solve(model, request)
        return request, result, info
    except HTTPException as exc:
        cause = exc.detail
    changed = {k: v for k, v in request.values.items() if previous.values.get(k) != v}
    starts = {k: previous.values.get(k, metadata["measures"][k[8:]] if k.startswith("measure/") else 0.)
              for k in changed}
    best = previous, base, metadata
    lo, hi = 0., 1.
    for _ in range(8):
        t = (lo + hi) / 2
        values = dict(previous.values)
        values.update({k: starts[k] + t*(x-starts[k]) for k, x in changed.items()})
        test = request.model_copy(update={"values": values})
        try:
            candidate, summary = solve(model, test)
        except HTTPException:
            hi = t
        else:
            best = test, candidate, summary
            lo = t
    accepted, result, info = best
    return accepted, result, dict(info, applied=accepted.values, limit=cause, fraction=lo)


def marker_rows(model):
    h = model.face.archetype
    for kind, layer in (("face", model.markers.handles), ("landmark", model.markers.indices)):
        for name, i in layer.items():
            prefix = f"{kind}/{name}/"
            other = model.peer(prefix + "y")
            yield dict(kind=kind, name=name, region=name.partition(".")[0],
                       vertex=int(h.body_vertex_indices[i]), peer=other.split("/")[1] if other else None,
                       secondary=bool(model.secondary(prefix + "y")))


def direction_packet(model, current, result, keys, pack):
    """Small changes about the accepted pose for local, non-publishing drag previews."""
    preset = current.preset
    dv, dj, dm = [], [], []
    for name in keys:
        if name not in model.limits[preset]:
            raise HTTPException(422, f"未知参数 {name}")
        base = result["measurements"][name[8:]] if name.startswith("measure/") else 0.
        value = float(current.values.get(name, base))
        lo, hi = model.limits[preset][name]
        scale = control_scale(model, current, name)
        end = max((lo*scale, hi*scale), key=lambda x: abs(x-value))
        if abs(end-value) < 1.e-8:
            raise HTTPException(422, "该方向没有可用范围")
        delta = .25*(end-value)
        values = {**current.values, name: value + delta}
        nxt = current.model_copy(update={"values": values})
        # A height probe can temporarily put another pin outside its scaled interval.
        # Only committed edits go through the full range and geometry checks.
        check_keys(model, nxt)
        sample = model.evaluate(preset, values, current.symmetric)
        dv.append((sample["vertices"] - result["vertices"])/delta)
        dj.append((sample["world_joints"] - result["world_joints"])/delta)
        dm.append({k: float((x-result["measurements"][k])/delta) for k, x in sample["measurements"].items()})
    return pack(np.vstack(dv), np.vstack(dj), dict(keys=keys, measures=dm))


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
        if frame := info.get("mouth"):
            info = dict(info, mouth=dict(frame, field=encode(mouth_field(mesh["vertices"], frame), "<f4")))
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
                state.update(presets=list(model.presets), dimensions=model.dimensions, quality=meta["quality"],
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

    def expression_asset(key):
        path = profiles[key][0] / "head_rig.npz"
        if path.is_file() and registered_mouth(get(key).body.archetype):
            return path

    @lru_cache(maxsize=1)
    def performance(version, asset, modified):
        # Rebind only when the accepted identity or the compiled head changes.
        import torch
        from ..anim_driver.head_rig import bind_performance
        from ..calibration.oral import MouthContacts

        model = get(active)
        arch = model.body.archetype
        _, teeth, _ = next(dental_meshes(model, result["vertices"], params.appearance))
        rig = bind_performance(arch, result, teeth, asset)
        return rig.to("cuda" if torch.cuda.is_available() else "cpu"), MouthContacts(arch)

    @router.post("/live/expression")
    def expression(request: ExpressionSamples, revision: str, mesh: bool = False):
        from ..anim_driver.head_rig import facial_inputs
        from ..anim_driver.performance import expression_probe, inspect_motion, timeline

        with lock:
            check(revision)
            asset = expression_asset(active) if active else None
            status = dict(profile=active, revision=revision, available=bool(asset))
            if not asset:
                if request.frames or request.probe or mesh:
                    raise HTTPException(422, "当前模型没有匹配的表情绑定")
                return status
            if request.probe and request.frames:
                raise HTTPException(422, "请选择内置测试或自定义帧")
            ensure_current()
            try:
                rig, contacts = performance(revision, asset, asset.stat().st_mtime_ns)
            except (ValueError, KeyError, OSError) as exc:
                raise HTTPException(422, "表情绑定失效，请重新检查头部和口腔资产") from exc
            names = rig.schema.gui_control_names
            if not request.frames and not request.probe:
                return dict(**status, controls=names, joints=rig.skeleton.num_joints)
            if request.probe:
                frames = timeline(rig, expression_probe(names))
            else:
                for row in request.frames:
                    for name, value in row.items():
                        if name not in names or not 0. <= value <= 1.:
                            raise HTTPException(422, f"表情通道或范围无效 {name}，有效幅度为 0 到 1")
                raw = [[row.get(k, 0.) for k in names] for row in request.frames]
                frames = (None, facial_inputs(rig, raw), None, None)
            poses = [] if mesh else None
            report = inspect_motion(get(active), contacts, rig, frames, request.frames, meshes=poses)
            info = dict(**status, **report, joints=rig.skeleton.num_joints, channels=len(names))
            return pack(np.concatenate(poses), [], info) if mesh else info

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
            extras = {}
            for side, vertices, faces in dental_meshes(get(active), result["vertices"], params.appearance):
                extras[side] = str(export_obj(vertices, faces, folder / f"teeth_{side}.obj"))
            return dict(revision=revision, snapshot=token, mesh=str(obj), parameters=str(snapshot), teeth=extras)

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
                saved.setdefault("appearance", {})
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

    @router.get("/live/joints")
    def joints(revision: str):
        with lock:
            check(revision)
            if not active:
                raise HTTPException(404, "请先载入角色")
            ensure_current()
            model = get(active)
            arch = model.body.archetype
            sk = arch.skeleton
            owners = arch.joint_plan.owners if arch.joint_plan else {}
            rules = model.info.get("bind_joints", {})
            points = result["world_joints"]
            base = model.baselines[params.preset]["world_joints"]
            rows = []
            for i, name in enumerate(sk.joint_names):
                parent = sk.parent_indices[i]
                anchor = sk.surface_joint_vertex_map.get(i)
                role = "surface" if anchor is not None else "dependent" if i in sk.dependent_joint_indices else "core"
                length = float(np.linalg.norm(points[i]-points[parent])*1000) if parent >= 0 else 0.
                original = float(np.linalg.norm(base[i]-base[parent])*1000) if parent >= 0 else 0.
                rows.append(dict(name=name, role=role, owner=owners.get(name), vertex=anchor,
                                 parent=sk.joint_names[parent] if parent >= 0 else None,
                                 conform=name in rules and bool(model.presets[params.preset]),
                                 follow_shape=rules.get(name, False), position_m=points[i].tolist(),
                                 length_mm=length, length_delta_mm=length-original))
            return dict(profile=active, preset=params.preset, revision=revision, joints=rows)

    @router.get("/live/landmarks")
    def landmarks(revision: str):
        with lock:
            check(revision)
            ensure_current()
            if active is None:
                raise HTTPException(404, "请先载入角色")
            points = [dict(row, position_m=result["vertices"][row["vertex"]].tolist())
                      for row in marker_rows(get(active))]
            return dict(profile=active, preset=params.preset, revision=revision, points=points)

    @router.post("/{key}/directions")
    def directions(key: str, request: Directions, revision: str):
        with lock:
            check(revision)
            if key != active:
                raise HTTPException(409, "当前角色已切换")
            ensure_current()
            return direction_packet(get(key), params, result, request.keys, pack)

    @router.get("/{key}/appearance")
    def appearance(key: str):
        with lock:
            values = params.appearance if key == active else {}
            rows = [dict(section=section, key=name, value=values.get(name, spec["default"]), **spec)
                    for section, name, spec in appearance_fields(get(key))]
            return dict(profile=key, revision=revision, controls=rows)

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
                elif name.endswith("/scale") or name.startswith("sculpt/"):
                    unit = "fraction"
                elif name.endswith(("/pitch", "/yaw", "/roll")):
                    unit = "degree"
                elif name.endswith(("/x", "/y", "/z")):
                    unit = "m"
                if edit.symmetric and peer in edit.values:
                    value = edit.values[peer] * (-1 if reversed_on_mirror(name) else 1)
                rows.append(dict(key=name, unit=unit, min=min(lo*factor, value), max=max(hi*factor, value),
                                 default=default, value=value, peer=peer))
                if name.startswith("measure/"):
                    spec = model.specs[name[8:]]
                    rows[-1].update(measure_kind=spec.kind, group=spec.category)
                if name in getattr(model, "mode_mm", {}):
                    rows[-1]["peak_mm_per_sigma"] = model.mode_mm[name]
                    kind, region, axis = name.split("/")
                    if stats := model.selection.get(kind, {}).get(region):
                        rows[-1].update(regional_energy=stats["retained"], source_mode=stats["source_indices"][int(axis)])
                if name.startswith("landmark/"):
                    rows[-1]["secondary"] = bool(model.secondary(name))
                if edit.symmetric and reversed_on_mirror(name) and not peer:
                    rows[-1]["locked"] = "调整此方向需关闭镜像"
            return dict(profile=key, preset=p, presets=list(model.presets), revision=revision,
                        symmetric=edit.symmetric, dimensions=model.dimensions, controls=rows)

    @router.get("/{key}")
    def topology(key: str):
        with lock:
            return dict(**describe(get(key)), hasExpressions=bool(expression_asset(key)))

    @router.post("/{key}/edit")
    def edit(key: str, request: NeutralEdit, revision: str | None = None,
             summary: bool = False, preview: bool = False, fit: bool = False):
        nonlocal active, params, result, meta
        with lock:
            if revision is not None:
                check(revision)
            unchanged = (key == active and result is not None and request.preset == params.preset
                         and request.symmetric == params.symmetric and request.values == params.values)
            if unchanged and request.appearance != params.appearance and not fit:
                check_appearance(get(key), request)
                mesh, info = result, {k: v for k, v in meta.items() if k not in ("limit", "fraction", "applied")}
                info["mouth"] = mouth_frame(get(key), mesh["vertices"], request.appearance)
            elif fit:
                if (revision is None or key != active or request.preset != params.preset
                        or request.symmetric != params.symmetric or not params.values.keys() <= request.values.keys()):
                    raise HTTPException(422, "自适应调节须从当前版本开始，并保留已锁定的参数")
                ensure_current()
                request, mesh, info = fit_gesture(get(key), request, params, result, meta)
            else:
                mesh, info = solve(get(key), request)
            # Existing stateless preview clients never publish to the live document.
            if revision is not None and not preview:
                active, params, result, meta = key, request, mesh, info
                published = advance()
                if summary:
                    return dict(live(), **{k: info[k] for k in ("limit", "fraction") if k in info})
                info = dict(info, revision=published)
            return info if summary else packet(mesh, info)

    return router
