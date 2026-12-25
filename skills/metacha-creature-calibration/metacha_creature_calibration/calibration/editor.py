"""Shared, non-destructive region editing for the studio and calibration skill."""
from copy import copy, deepcopy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..core.specs import PatchSpec
from ..core.validator import DatasetValidator
from .checks import region_weights, validate_plan
from .geometry import inspect_geometry
from .face_landmarks import check_markers
from .views import SIZE, VIEWS, project, raster


def snapshot(arch):
    # Mesh, skin and patch buffers are immutable. Edits replace patch arrays.
    state = copy(arch)
    state.regions = [copy(r) for r in arch.regions]
    for field in ("joint_plan", "skeleton", "measurements", "landmarks"):
        setattr(state, field, deepcopy(getattr(arch, field)))
    return state


def check(arch):
    DatasetValidator.validate_archetype(arch, require_skeleton=False).raise_if_invalid()
    validate_plan(arch)
    check_markers(arch)
    if not arch.regions or any(not len(r.vertex_indices) for r in arch.regions):
        raise ValueError("请先为所有区域绘制权重")
    if np.any(region_weights(arch).sum(1) < .99):
        raise ValueError("存在未覆盖的顶点，请先填充分区")


def store_weights(arch, weights):
    for r, col in zip(arch.regions, weights.T):
        ids = np.flatnonzero(col > 1e-7)
        r.vertex_indices = ids.astype(np.int32)
        r.weights = col[ids].astype(np.float32)
        if len(ids) and r.gizmo_vertex_index not in ids:
            r.gizmo_vertex_index = int(col.argmax())


class CalibrationEditor:
    def __init__(self, arch):
        self.arch = snapshot(arch)
        self.undo, self.redo = [], []
        self._projection = None
        e = np.vstack([arch.faces[:, [0, 1]], arch.faces[:, [1, 2]], arch.faces[:, [2, 0]]])
        n = arch.num_vertices
        adj = csr_matrix((np.ones(len(e)), e.T), shape=(n, n))
        adj = (adj + adj.T).astype(bool).astype(np.float32)
        self.average = adj.multiply(1 / np.maximum(adj.sum(1), 1)).tocsr()

    def visible(self, view):
        arch = self.arch
        if isinstance(view, str):
            if view not in VIEWS:
                raise ValueError("未知视角")
            q = project(arch.vertices, VIEWS[view], arch.up_axis)(arch.vertices)
        else:
            matrix = np.asarray(view, float)
            if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
                raise ValueError("无效相机")
            q = arch.vertices @ matrix[:, :3].T + matrix[:, 3]
        if self._projection is None or not np.array_equal(self._projection[0], q):
            ids, _ = raster(q, arch.faces)
            self._projection = (q, ids)
        return self._projection

    def selection(self, c):
        q, ids = self.visible(c.get("view", "front"))
        points = np.asarray(c["points"], float)
        polygon = c["op"] == "polygon"
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < (3 if polygon else 1)
                or not np.isfinite(points).all() or np.abs(points).max() > SIZE*4):
            raise ValueError("标记点无效或数量不足")
        mask = Image.new("L", (SIZE, SIZE))
        draw = ImageDraw.Draw(mask)
        path = [tuple(p) for p in points]
        if polygon:
            draw.polygon(path, fill=255)
        else:
            radius = int(c.get("radius", 10))
            if not 1 <= radius <= SIZE:
                raise ValueError("笔刷半径超出范围")
            draw.line(path, fill=255, width=2*radius, joint="curve")
            for x, y in path:
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=255)
        covered = np.asarray(mask) > 0
        face_ids = ids[covered & (ids >= 0)]
        if not len(face_ids):
            raise ValueError("没有选中可见表面")
        # Restrict to the visible triangles, including subpixel vertices on their edges.
        verts = np.unique(self.arch.faces[np.unique(face_ids)])
        xy = np.rint(q[verts, :2]).astype(int)
        inside = ((xy >= 0) & (xy < SIZE)).all(1)
        x, y = xy[inside].T
        selected = verts[inside][covered[y, x]]
        if not len(selected):
            raise ValueError("选区内没有顶点，请放大笔刷")
        return selected

    def execute(self, command):
        op = command["op"]
        if op in ("undo", "redo"):
            src, dst = (self.undo, self.redo) if op == "undo" else (self.redo, self.undo)
            if not src:
                raise ValueError("没有可回退的编辑")
            dst.append(self.arch)
            self.arch = src.pop()
        else:
            candidate = snapshot(self.arch)
            self._apply(candidate, command)
            self.undo.append(self.arch)
            self.undo = self.undo[-40:]
            self.redo.clear()
            self.arch = candidate

    def _apply(self, a, c):
        op = c["op"]
        names = [r.name for r in a.regions]
        if op in ("create", "rename", "landmark"):
            name = c["name"].strip()
            if not name or len(name) > 80 or (op != "landmark" and name in names):
                raise ValueError("名称为空、过长或已存在")
            if op == "landmark":
                q, ids = self.visible(c.get("view", "front"))
                x, y = np.rint(c["points"][0]).astype(int)
                if not (0 <= x < SIZE and 0 <= y < SIZE) or ids[y, x] < 0:
                    raise ValueError("请选择网格表面")
                tri = a.faces[ids[y, x]]
                index = int(tri[np.linalg.norm(q[tri, :2]-[x, y], axis=1).argmin()])
                editable = a.domain == "face" and name.startswith(("handle.", "detail."))
                old = a.landmarks.get(name)
                if editable:
                    mirror = a.symmetry_vertex_map
                    if mirror is not None and old is not None:
                        prefix = name.split(".")[0] + "."
                        peer = next((k for k, i in a.landmarks.items()
                                     if k.startswith(prefix) and i == mirror[old]), None)
                        if peer == name:
                            mid = tri[mirror[tri] == tri]
                            if not len(mid):
                                raise ValueError("中线点请选在对称轴上")
                            index = int(mid[np.linalg.norm(q[mid, :2]-[x, y], axis=1).argmin()])
                        elif peer:
                            a.landmarks[peer] = int(mirror[index])
                a.landmarks[name] = index
                if editable and old is not None:
                    check_markers(a)
                return
            if op == "create":
                a.regions.append(PatchSpec(name, np.array([], np.int32), np.array([], np.float32)))
                return
        if op == "joint":
            self._joint(a, c)
            return
        old = c["region"]
        k = names.index(old)
        r = a.regions[k]
        plan = a.joint_plan
        if op in ("rename", "delete"):
            deleting = op == "delete"
            if deleting:
                if len(names) == 1 or (plan and old in plan.owners.values()) or any(
                    old in m.solve_regions or "joint_"+old in m.solve_regions for m in a.measurements
                ):
                    raise ValueError("仍有骨段或测量引用该区域，无法删除")
                name = None
                a.regions.pop(k)
            else:
                r.name = name
                if plan:
                    plan.owners = {j: name if v == old else v for j, v in plan.owners.items()}
                mapping = {old: name, "joint_"+old: "joint_"+name}
                for m in a.measurements:
                    m.solve_regions = [mapping.get(x, x) for x in m.solve_regions]
            if a.domain == "face":
                for marker in list(a.landmarks):
                    if marker == "handle." + old or marker.startswith(f"detail.{old}."):
                        anchor = a.landmarks.pop(marker)
                        if not deleting:
                            parts = marker.split(".")
                            parts[1] = name
                            a.landmarks[".".join(parts)] = anchor
            if plan and old in plan.limits:
                limit = plan.limits.pop(old)
                if not deleting:
                    plan.limits[name] = limit
            for other in a.regions:
                if other.symmetric_partner == old:
                    other.symmetric_partner = name
            return
        w = region_weights(a)
        strength = float(c.get("strength", 1))
        if not 0 < strength <= 1:
            raise ValueError("强度必须在 (0, 1] 之间")
        if op == "mirror":
            if a.symmetry_vertex_map is None and a.symmetry_mode != "bilateral":
                raise ValueError("当前原型没有镜像关系")
            peer = names.index(c.get("target") or r.symmetric_partner)
            if peer == k:
                raise ValueError("请选择另一个镜像目标区")
            mirror = a.symmetry_vertex_map
            if mirror is None:
                mirror = cKDTree(a.vertices).query(a.vertices * [-1, 1, 1])[1]
            if np.any(mirror < 0) or np.any(mirror >= len(w)):
                raise ValueError("镜像映射不完整")
            ids = np.flatnonzero((w[mirror, k] > 0) | (w[:, peer] > 0))
            target = w[mirror[ids], k]
            k = peer
        elif op in ("brush", "erase", "polygon", "smooth"):
            ids = self.selection(c) if c.get("points") else None
            if op == "smooth":
                if ids is None:
                    ids = np.arange(len(w))
                target = (self.average @ w[:, k])[ids]
            else:
                if ids is None:
                    raise ValueError("需要指定笔刷或套索坐标")
                target = 0 if op == "erase" else 1
        else:
            raise ValueError("未知编辑操作")
        value = np.clip((1-strength)*w[ids, k] + strength*target, 0, 1)
        w[ids, k] = 0
        other = w[ids].sum(1)
        # On a fully painted patch recover the pre-stroke mixture before erasing.
        missing = ids[(other == 0) & (value < 1)]
        if len(missing):
            for previous in reversed(self.undo):
                if [p.name for p in previous.regions] != names:
                    continue
                prior = region_weights(previous)[missing]
                prior[:, k] = 0
                w[missing] = prior
                missing = missing[prior.sum(1) == 0]
                if not len(missing):
                    break
            if len(missing) and op in ("erase", "mirror"):
                # Restore a neighboring mixture along the surface, never across a gap.
                seeds = np.flatnonzero(w.sum(1) - w[:, k] > 1e-7)
                graph = self.average.copy()
                i, j = graph.nonzero()
                graph.data = np.linalg.norm(a.vertices[i] - a.vertices[j], axis=1)
                _, _, nearest = dijkstra(graph, indices=seeds, min_only=True, return_predecessors=True)
                if np.any(nearest[missing] < 0):
                    raise ValueError("连通区域内没有其他分区可以接收权重")
                w[missing] = w[nearest[missing]]
                w[missing, k] = 0
            other = w[ids].sum(1)
        w[ids] *= ((1-value) / np.maximum(other, 1e-8))[:, None]
        w[ids, k] = value
        store_weights(a, w)

    @staticmethod
    def _joint(a, c):
        sk = a.skeleton
        name, role = c["joint"], c["role"]
        i = sk.joint_index(name)
        if not i or role not in ("core", "dependent", "surface"):
            raise ValueError("根关节不可修改或分类无效")
        plan = a.joint_plan
        if plan and (name in plan.followers or name in plan.followers.values()
                     or name in plan.carriers or name in plan.carriers.values()):
            raise ValueError("该关节参与骨段传递，须同步调整标定配置")
        if not sk.core_joint_indices:
            sk.core_joint_indices = sorted(set(range(sk.num_joints)) - set(sk.dependent_joint_indices)
                                           - set(sk.surface_joint_vertex_map))
        for group in (sk.core_joint_indices, sk.dependent_joint_indices):
            if i in group:
                group.remove(i)
        sk.surface_joint_vertex_map.pop(i, None)
        if plan:
            plan.owners.pop(name, None)
            if name in plan.fixed:
                plan.fixed.remove(name)
        if role == "core":
            sk.core_joint_indices.append(i)
            if plan:
                if c.get("owner") not in [r.name for r in a.regions]:
                    raise ValueError("请选择骨段所属区域")
                plan.owners[name] = c["owner"]
        elif role == "dependent":
            sk.dependent_joint_indices.append(i)
        else:
            anchor = int(c["anchor"])
            if not 0 <= anchor < a.num_vertices:
                raise ValueError("贴表骨需要有效锚点")
            sk.surface_joint_vertex_map[i] = anchor

    def validate(self):
        check(self.arch)
        return inspect_geometry(self.arch)

    def save(self, directory):
        check(self.arch)
        version = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        out = Path(directory) / version
        out.mkdir(parents=True, exist_ok=False)
        self.arch.save(out)
        return out
