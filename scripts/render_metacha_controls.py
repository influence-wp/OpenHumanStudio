"""Render paired MetaCha controls off-line with identical framing and a displacement map (pip install moderngl)."""
import argparse
import json
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

from openhuman.rigger.neutral import NeutralEditor


def projected_motion(vertices, faces, focus, span_px=800):
    """Approximate visible support by rasterizing neutral triangle IDs from 24 views."""
    ctx = moderngl.create_standalone_context()
    width = int(1.28*span_px)
    target = ctx.simple_framebuffer((width, width), components=1, dtype="f4")
    target.use()
    ctx.enable(moderngl.DEPTH_TEST)
    shader = ctx.program(vertex_shader="""#version 330
        in vec3 p;
        void main(){gl_Position=vec4(p,1);}""", fragment_shader="""#version 330
        out float id;
        void main(){id=gl_PrimitiveID+1.;}""")
    idx = ctx.buffer(faces.astype("i4").tobytes())
    buf = ctx.buffer(reserve=vertices.size*4)
    vao = ctx.simple_vertex_array(shader, buf, "p", index_buffer=idx)
    scale = span_px / np.ptp(vertices[focus], axis=0).max()
    directions, masks = [], []
    for pitch in (0., np.pi/4, -np.pi/4):
        for yaw in np.arange(8)*np.pi/4:
            z = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
            x = np.array([np.cos(yaw), 0., -np.sin(yaw)])
            xyz = vertices @ np.stack([x, np.cross(z, x), z]).T
            xyz -= (xyz[focus].min(0) + xyz[focus].max(0)) / 2
            xyz[:, :2] *= 2*scale/target.width
            xyz[:, 2] *= -.97/np.abs(xyz[:, 2]).max()
            buf.write(xyz.astype("f4").tobytes())
            target.clear()
            vao.render()
            ids = np.frombuffer(target.read(components=1, dtype="f4"), dtype="f4").astype(np.int32)
            mask = np.zeros(len(vertices), bool)
            mask[faces[np.bincount(ids, minlength=len(faces)+1)[1:] > 0]] = True
            directions.append(z)
            masks.append(mask)
    ctx.release()
    rays, visible = np.array(directions, np.float32).T, np.array(masks).T

    def measure(delta):
        d = delta * scale
        # Drop the viewing component and reject occluded surface triangles.
        squared = (d*d).sum(1, keepdims=True) - (d @ rays)**2
        pixels = np.sqrt(np.maximum(squared, 0))*visible
        peak = pixels.max(0)
        return dict(span_px=span_px, peak_px=float(peak.max()), views_above_px=int((peak >= 1).sum()),
                    vertices_above_px=int((pixels >= 1).sum(0).max()))
    return measure


def renderer(faces, size):
    ctx = moderngl.create_standalone_context()
    shader = ctx.program(vertex_shader="""#version 330
        in vec3 p, n, color;
        out vec3 normal, albedo;
        void main(){gl_Position=vec4(p,1); normal=n; albedo=color;}""", fragment_shader="""#version 330
        in vec3 normal, albedo;
        out vec4 c;
        void main(){
          vec3 n=normalize(normal);
          float light=.31+.64*max(dot(n,normalize(vec3(-.58,.8,.74))),0.)
                         +.34*max(dot(n,normalize(vec3(.6,.5,-.72))),0.);
          c=vec4(albedo*light,1);
        }""")
    target = ctx.simple_framebuffer((size*2, size*2), components=3)
    ctx.enable(moderngl.DEPTH_TEST)
    target.use()
    idx = ctx.buffer(faces.astype("i4").tobytes())

    def draw(points, rgb=(.80, .855, .91)):
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        smooth = np.column_stack([np.bincount(faces.ravel(), np.repeat(x, 3), minlength=len(points))
                                  for x in normals.T])
        smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)
        clip = points.copy()
        clip[:, 2] *= -.9 / max(abs(points[:, 2]).max(), 1e-6)
        data = np.column_stack((clip, smooth, np.broadcast_to(rgb, points.shape)))
        buf = ctx.buffer(data.astype("f4").tobytes())
        vao = ctx.simple_vertex_array(shader, buf, "p", "n", "color", index_buffer=idx)
        target.clear(.065, .092, .136)
        vao.render()
        image = Image.frombytes("RGB", target.size, target.read())
        vao.release()
        buf.release()
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((size, size), Image.Resampling.LANCZOS)

    return draw


def panel(draw, low, base, high, focus, look, size):
    z = look / np.linalg.norm(look)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    rotation = np.stack([x, np.cross(z, x), z])
    bounds = np.concatenate([v[focus] for v in (low, base, high)]) @ rotation.T
    center = (bounds.max(0)+bounds.min(0)) / 2
    extent = max(np.ptp(bounds[:, :2], axis=0).max(), .08*np.ptp(base, axis=0).max())
    motion = np.linalg.norm(high-low, axis=1)
    peak = max(float(motion.max()), 1e-8)
    fraction = (motion/peak)[:, None]
    rgb = (1-fraction)*[.14, .25, .42] + fraction*[1., .57, .08]
    strip = Image.new("RGB", (size*4, size))
    for i, v in enumerate((low, base, high, base)):
        view = (v @ rotation.T - center) * (1.65/extent)
        strip.paste(draw(view, rgb) if i == 3 else draw(view), (i*size, 0))
    return strip, float(motion.max()*1000)


def run(root, out, preset, query, size):
    ed = NeutralEditor(root/"models")
    body, head = ed.body.archetype, ed.face.archetype
    base = ed.baselines[preset]
    v = base["vertices"]
    project = [projected_motion(v, body.faces, focus) for focus in (slice(None), head.body_vertex_indices)]
    regional = {}
    for r in body.regions:
        if any(key.startswith((f"joint/{r.name}/", f"shape/{r.name}/")) and
               (not query or any(s in key for s in query)) for key in ed.controls):
            core = r.vertex_indices[r.weights >= .5*r.weights.max()]
            if len(core) > 1 and np.ptp(v[core], axis=0).max() > 0:
                regional[r.name] = projected_motion(v, body.faces, core, 1600)
    draw = renderer(body.faces, size)
    up = "XYZ".index(body.up_axis.upper())
    extent = np.ptp(v, axis=0)
    groups = {r.name: r for r in body.regions}
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for i, (key, bounds) in enumerate(ed.limits[preset].items()):
        if query and not any(s in key for s in query):
            continue
        kind, _, suffix = key.partition("/")
        name = suffix if kind == "measure" else suffix.partition("/")[0]
        views = []
        for value in bounds:
            result = ed.evaluate(preset, {key: value}, False)
            points = result["vertices"].copy()
            # Align the root height so planting a foot does not light up the entire trunk.
            if key != "measure/"+str(ed.size):
                points[:, up] -= result["world_joints"][0, up] - base["world_joints"][0, up]
            views.append(points)
        low, high = views
        face = kind in ("face", "landmark")
        focus = head.body_vertex_indices if face else np.arange(len(v))
        if kind in ("joint", "shape"):
            r = groups[name]
            focus = r.vertex_indices[r.weights >= .32*r.weights.max()]
            if kind == "joint":
                movement = np.linalg.norm(high-low, axis=1)
                focus = np.union1d(focus, np.flatnonzero(movement >= .65*movement.max()))
        elif kind == "measure" and ed.specs[name].kind not in ("axis", "semantic"):
            movement = np.linalg.norm(high-low, axis=1)
            focus = np.flatnonzero(movement >= .12*movement.max())
        # Frame from the side of the selected region. Look toward the back for posterior patches.
        middle = v[focus].mean(0)
        side = np.sign(middle[0]) or 1.
        if face:
            tag = name.split(".")[0]
            r = next(r for r in head.regions if r.name == tag)
            center = (v[focus[ed.markers.indices[name]]] if kind == "landmark" else
                      np.average(v[focus[r.vertex_indices]], axis=0, weights=r.weights))
            direction = (center-middle)/np.maximum(np.ptp(v[focus], axis=0), 1e-6)
            if abs(direction[0]) > .27 and abs(direction[0]) > abs(direction[2]):
                look = (np.sign(direction[0]), .1, .32)
            else:
                look = ((np.sign(center[0]) or 1.) * (.82 if extent[2] > extent[1] else .4),
                        .09, -1. if direction[2] < -.2 else 1.)
            # Frame the affected feature rather than the whole head, including any falloff.
            motion = np.linalg.norm(high[focus]-low[focus], axis=1)
            focus = focus[motion >= .10*motion.max()]
        else:
            back = middle[2] < v[:, 2].mean() - .15*extent[2]
            look = (side, .1, .25) if extent[2] > extent[1] else (.24*side, .05, 1.)
            if back:
                look = (.45*side, .1, -1.)
        image, peak = panel(draw, low, v, high, focus, np.asarray(look), size)
        filename = f"{i:04}.png"
        image.save(out/filename, compress_level=2)
        motion = np.maximum(np.linalg.norm(low-v, axis=1), np.linalg.norm(high-v, axis=1)) * 1000
        rows.append(dict(key=key, preset=preset, bounds=bounds, peak_to_peak_mm=peak, image=filename,
                         peak_mm=float(motion.max()), half_peak_vertices=int((motion > .5*motion.max()).sum())))
        if key.rpartition("/")[2].isdigit():
            rows[-1]["visible"] = project[face](high-low)
            if not face and name in regional:
                rows[-1]["regional"] = regional[name](high-low)
    (out/"list.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(root.name, preset, len(rows), "panels", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preset", default="mean")
    parser.add_argument("--query", nargs="+")
    parser.add_argument("--size", type=int, default=320)
    args = parser.parse_args()
    if not args.out and (args.query or args.preset != "mean"):
        parser.error("Supply --out when rendering a subset or a different preset")
    run(args.root, args.out or args.root/"qa"/"panels", args.preset, args.query, args.size)
