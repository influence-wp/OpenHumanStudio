"""Orthographic audit views. Pixel coordinates refer to individual panels."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .checks import region_weights, rest_positions

VIEWS = {"front": (0, 0, 1), "back": (0, 0, -1), "left": (1, 0, 0),
         "right": (-1, 0, 0), "top": (0, 1, 0), "bottom": (0, -1, 0),
         "oblique": (1, .45, 1), "below": (-1, -.65, 1)}
SIZE = 448
BONE_LAYERS = {
    "core": ("核心骨", "#00efff"),
    "dependent": ("依赖骨", "#ffbc32"),
    "surface": ("贴表骨", "#ff5588"),
}


def project(points, direction, up_axis):
    look = np.array(direction, float)
    look /= np.linalg.norm(look)
    up = np.array([0., 1., 0.]) if abs(look[1]) < .99 else np.array([0., 0., -1.])
    right = np.cross(up, look)
    right /= np.linalg.norm(right)
    frame = np.stack([right, np.cross(right, look), look])
    if up_axis.upper() == "Z":
        frame = frame[:, [0, 2, 1]]
        frame[:, 1] *= -1
    v = points @ frame.T
    scale = (SIZE - 36) / np.ptp(v[:, :2], axis=0).max()
    center = (v[:, :2].min(0) + v[:, :2].max(0)) / 2

    def camera(p):
        q = p @ frame.T
        q[:, :2] = (q[:, :2] - center) * scale + SIZE / 2
        return q
    return camera


def raster(points, faces):
    tri = points[faces]
    ids = np.full((SIZE, SIZE), -1, np.int32)
    depth = np.full(ids.shape, -np.inf)
    for i, (a, b, c) in enumerate(tri):
        x0, y0 = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c)[:2]).astype(int), 0)
        x1, y1 = np.minimum(np.floor(np.maximum(np.maximum(a, b), c)[:2]).astype(int), SIZE - 1)
        if x1 < x0 or y1 < y0:
            continue
        u, v = b - a, c - a
        det = u[0]*v[1] - v[0]*u[1]
        if abs(det) < 1e-10:
            continue
        x = np.arange(x0, x1 + 1) - a[0]
        y = np.arange(y0, y1 + 1)[:, None] - a[1]
        s = (x*v[1] - y*v[0]) / det
        t = (y*u[0] - x*u[1]) / det
        z = a[2] + s*u[2] + t*v[2]
        part = np.s_[y0:y1+1, x0:x1+1]
        visible = (s >= 0) & (t >= 0) & (s+t <= 1) & (z > depth[part])
        depth[part][visible] = z[visible]
        ids[part][visible] = i
    return ids, depth.astype(np.float32)


def measurement_paths(arch, camera):
    """Project the exact tape points used by the calibrated measurements."""
    from .measurements import _eval_contour_points_np

    for spec in arch.measurements:
        if spec.kind == "semantic":
            continue
        points = _eval_contour_points_np(arch.vertices, spec)
        if points is None or len(points) < 2:
            continue
        if spec.kind in ("axis", "height"):
            # Display only the measured component, even when the endpoints lie on different limbs.
            ends = np.repeat(points[1:2], 2, axis=0)
            ends[0, spec.axis] = points[0, spec.axis]
            yield "axis", camera(ends)[:, :2]
        elif spec.kind == "circumference":
            yield "ring", camera(np.vstack((points, points[0])))[:, :2]
        else:
            yield "length", camera(points)[:, :2]


def measurement_view(arch, camera, base):
    # Supersampling smooths the stroke without moving the sampled geometry.
    overlay = Image.new("RGBA", (4*SIZE, 4*SIZE))
    draw = ImageDraw.Draw(overlay)
    for kind, xy in measurement_paths(arch, camera):
        points = [tuple(p) for p in np.rint(xy*4).astype(int)]
        color = {"axis": "#fd86ad", "length": "#ffc76a", "ring": "#32edce"}[kind]
        for width, ink in ((12, "#102538"), (7, color)):
            draw.line(points, fill=ink, width=width, joint="curve")
            if kind == "axis":
                for x, y in points:
                    draw.line((x-16, y, x+16, y), fill=ink, width=width)
    return Image.alpha_composite(base.convert("RGBA"), overlay.resize(base.size, Image.Resampling.LANCZOS))


def render(arch, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    from .checks import fingerprint
    import json
    (directory / "mesh.json").write_text(json.dumps(dict(up=arch.up_axis,
        key=fingerprint(arch.vertices, arch.faces, arch.up_axis))), encoding="utf-8")
    v, f, sk = arch.vertices, arch.faces, arch.skeleton
    from .face_landmarks import check_markers
    markers = check_markers(arch)
    fields = region_weights(arch)
    palette = np.random.default_rng(17).integers(45, 246, (max(len(arch.regions), sk.num_joints if sk else 0), 3))
    if sk:
        joints = rest_positions(sk)
    summary = Image.new("RGB", (4 * SIZE, 2 * SIZE))
    for index, (name, direction) in enumerate(VIEWS.items()):
        camera = project(v, direction, arch.up_axis)
        q = camera(v)
        ids, depth = raster(q, f)
        np.savez_compressed(directory / (name + ".npz"), face=ids, depth=depth)
        a, b, c = q[f].transpose(1, 0, 2)
        n = np.cross(b-a, c-a)
        n[:, :2] *= (SIZE-36) / np.ptp(v, axis=0).max()
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        light = .35 + .65 * np.abs(n @ [-.3, -.4, .86])
        def panel(rgb):
            pixels = np.clip((light[:, None] * rgb)[ids], 0, 255).astype(np.uint8)
            pixels[ids < 0] = (18, 24, 36)
            return Image.fromarray(pixels)
        base = panel(np.array([215, 218, 226]))
        summary.paste(base, ((index % 4)*SIZE, (index // 4)*SIZE))
        panels = [base]
        if arch.measurements and name in ("front", "left", "oblique"):
            measurement_view(arch, camera, base).save(directory / f"{name}_measurements.png")
        for layer, points in markers.items():
            dots = base.copy()
            draw = ImageDraw.Draw(dots)
            radius, color = (5, "#16dfbc") if layer == "handle" else (3, "#fcb555")
            for i in points.values():
                x, y = np.rint(q[i, :2]).astype(int)
                if depth[y, x] - q[i, 2] <= np.ptp(v, axis=0).max() * .008:
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="#152134")
            dots.save(directory / f"{name}_{layer}.png")
        if sk:
            backdrop = panel(np.array([103, 110, 124]))
            layers = {key: backdrop.copy() for key in BONE_LAYERS}
            pens = {key: ImageDraw.Draw(image) for key, image in layers.items()}
            xy = camera(joints)[:, :2].astype(int).tolist()
            for i, parent in enumerate(sk.parent_indices):
                key = "surface" if i in sk.surface_joint_vertex_map else (
                    "dependent" if i in sk.dependent_joint_indices else "core")
                draw = pens[key]
                color = BONE_LAYERS[key][1]
                x, y = xy[i]
                if parent >= 0:
                    draw.line([tuple(xy[parent]), (x, y)], fill=color, width=2)
                draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
            for key, image in layers.items():
                image.save(directory / f"{name}_{key}.png")
        for weights in (fields, arch.default_skin_weights):
            if weights is not None and weights.shape[1]:
                rgb = weights @ palette[:weights.shape[1]]
                rgb[weights.sum(1) == 0] = (255, 0, 0)
                panels.append(panel(rgb[f].mean(1)))
        if fields.shape[1]:
            jump = np.ptp(fields[f], axis=1).max(1)
            panels.append(panel(np.stack([255*jump, 175*(1-jump), 70*(1-jump)], axis=1)))
        sheet = Image.new("RGB", (len(panels)*SIZE, SIZE))
        for i, image in enumerate(panels):
            sheet.paste(image, (i*SIZE, 0))
        sheet.save(directory / (name + ".png"))
    summary.thumbnail((1000, 500))
    summary.save(directory / "overview.png")
