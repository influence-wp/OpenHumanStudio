"""Single local editing session, shared by the browser and calibration skill."""
from threading import RLock
from pathlib import Path
from base64 import b64encode

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
import json
import gzip
from functools import lru_cache
import numpy as np

from ..calibration.checks import rest_positions
from ..calibration.editor import CalibrationEditor
from ..core.specs import ArchetypeSpec
from ..rigger.aux_rig_transfer import AuxRigTemplate


def encode(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def mesh(arch):
    return dict(vertices=encode(arch.vertices, "<f4"), faces=encode(arch.faces, "<u4"),
                up=arch.up_axis, name=arch.name)


def regions(arch):
    return [dict(name=r.name, peer=r.symmetric_partner, ids=encode(r.vertex_indices, "<u4"),
                 w=encode(r.weights, "<f4")) for r in arch.regions]


def calibration_routes(root, *, template=None, three=None):
    router = APIRouter()
    lock = RLock()
    outputs = (root / "outputs").resolve()
    versions = outputs / "calibration" / "versions"
    template = template or (root / "assets/form-v1.bin")
    if not template.is_file():
        template = None
    three = three or (root / "node_modules/three")
    studio = Path(__file__).parent / "static"
    session = None
    current = None
    revision = 0
    saved_arch = None

    def assets():
        found = []
        for p in outputs.rglob("archetype_meta.json"):
            path = p.parent.resolve()
            if path.is_relative_to(outputs) and (path / "archetype_geo.npz").is_file():
                found.append(path.relative_to(outputs).as_posix())
        return sorted(set(found))

    def load(key):
        if key not in assets():
            raise ValueError("请从项目原型列表中选择资产")
        return ArchetypeSpec.load(outputs / key)

    @router.get("/calibration")
    def page():
        html = (studio / "calibration.html").read_text("utf-8")
        prefix = "/api/calibration/lib/" if (three / "build/three.module.js").exists() else "https://unpkg.com/three@0.181.2/"
        return Response(html.replace("__THREE__/", prefix), media_type="text/html")

    @router.get("/api/calibration/ui/{file}")
    def static_file(file: str):
        if file not in ("calibration.css", "calibration.js", "calibration-view.js"):
            raise HTTPException(404)
        return FileResponse(studio / file, media_type="text/css" if file.endswith(".css") else "text/javascript")

    @router.get("/api/calibration/lib/{file:path}")
    def module(file: str):
        if file not in ("build/three.module.js", "build/three.core.js", "examples/jsm/controls/OrbitControls.js"):
            raise HTTPException(404)
        if not (three / file).is_file():
            raise HTTPException(404)
        return FileResponse(three / file, media_type="text/javascript")

    @router.get("/api/calibration/assets")
    def catalog():
        return dict(assets=assets(), template=bool(template))

    @router.get("/api/calibration/reference")
    def reference(asset: str):
        if asset == "@metahuman" and template:
            return Response(reference_json(), media_type="application/json")
        if asset not in assets():
            raise HTTPException(404, "未找到参考原型")
        a = load(asset)
        return dict(**mesh(a), regions=regions(a), joints=joint_info(a))

    @lru_cache(maxsize=1)
    def reference_json():
        t = AuxRigTemplate.from_metahuman_form_bin(template)
        with gzip.open(template) as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8)[4:], "little")))
        surface = {j for _, j in header["surface"]}
        dependent = {j for j, _ in header["dependent"]}
        joints = [dict(name=name, parent=int(t.parent_indices[i]), xyz=t.world_joints[i].tolist(),
                       role="surface" if i in surface else "dependent" if i in dependent else "core")
                  for i, name in enumerate(t.joint_names)]
        masks = []
        for name, w in t.region_masks.items():
            ids = np.flatnonzero(w > 0)
            masks.append(dict(name=name, ids=encode(ids, "<u4"), w=encode(w[ids], "<f4")))
        return json.dumps(dict(vertices=encode(t.vertices, "<f4"), faces=encode(t.faces, "<u4"),
                               up="Y", name="MetaHuman", regions=masks, joints=joints))

    def joint_info(a):
        sk = a.skeleton
        joints = []
        if sk:
            for i, pos in enumerate(rest_positions(sk)):
                name = sk.joint_names[i]
                anchor = sk.surface_joint_vertex_map.get(i)
                role = "surface" if anchor is not None else ("dependent" if i in sk.dependent_joint_indices else "core")
                joints.append(dict(name=name, parent=int(sk.parent_indices[i]), xyz=pos.tolist(), role=role,
                                   anchor=int(anchor) if anchor is not None else None,
                                   owner=a.joint_plan.owners.get(name) if a.joint_plan else None))
        return joints

    def state(full):
        a = session.arch
        return dict(asset=current, revision=revision, saved=a is saved_arch, undo=bool(session.undo), redo=bool(session.redo),
                    regions=regions(a), joints=joint_info(a), landmarks={k: int(v) for k, v in a.landmarks.items()},
                    **(mesh(a) if full else {}))

    @router.get("/api/calibration/state")
    def read(since: int = -1):
        nonlocal current, session, saved_arch
        with lock:
            if session is None:
                found = assets()
                if not found:
                    raise HTTPException(404, "outputs 下没有可编辑原型")
                current = found[0]
                session = CalibrationEditor(load(current))
                saved_arch = session.arch
            return dict(revision=revision) if since == revision else state(True)

    @router.post("/api/calibration/command")
    def command(c: dict):
        nonlocal current, session, revision, saved_arch
        with lock:
            if session is None or c.get("revision") != revision:
                raise HTTPException(409, "编辑已更新，请刷新后重试")
            try:
                op = c["op"]
                if op == "open":
                    if session.arch is not saved_arch and not c.get("discard"):
                        raise ValueError("存在未保存修改")
                    session = CalibrationEditor(load(c["asset"]))
                    current = c["asset"]
                    saved_arch = session.arch
                elif op == "validate":
                    return dict(revision=revision, report=session.validate())
                elif op == "save":
                    current = session.save(versions).relative_to(outputs).as_posix()
                    saved_arch = session.arch
                else:
                    session.execute(c)
                revision += 1
                return state(op == "open")
            except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
                raise HTTPException(422, str(exc)) from exc

    return router


def create_app(root, **options):
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse
    app = FastAPI(title="MetaCha Creature Calibration")
    app.include_router(calibration_routes(root, **options))

    @app.get("/")
    def home():
        return RedirectResponse("/calibration")
    return app
