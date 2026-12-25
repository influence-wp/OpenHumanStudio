"""Read animation curves as data. Source characters and scene assets are never imported."""
import csv
from pathlib import Path

import numpy as np
import torch

from ..core.teeth import oral_asset
from .cmu import retarget_cmu
from .curve_player import AnimationClip
from .head_rig import facial_inputs


def facial_clip(path, labels, *, fps=None):
    """Read a Live Link Face CSV, Unity float-curve clip, or native AnimationClip."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError("Empty facial recording")
        if fps is None:
            # Integer timecode counts within full seconds, including the first frame at zero.
            seconds = [row["Timecode"].split(":") for row in rows]
            rollover = [int(a[3])+1 for a, b in zip(seconds, seconds[1:]) if a[:3] != b[:3]]
            if not rollover:
                raise ValueError("Provide a frame rate for a subsecond recording")
            fps = max(rollover)
        channels = {k.lower(): np.array([float(row[k]) for row in rows]) for k in rows[0]
                    if k.lower() in {name.lower() for name in labels}}
    elif path.suffix.lower() == ".anim":
        import yaml
        text = path.read_text(encoding="utf-8-sig")
        clip = yaml.load(text[text.index("AnimationClip:"):], Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["AnimationClip"]
        fps = fps or float(clip["m_SampleRate"])
        times = np.arange(round(clip["m_AnimationClipSettings"]["m_StopTime"]*fps)+1)/fps
        channels = {}
        for channel in clip["m_FloatCurves"]:
            if not channel["attribute"].startswith("blendShape."):
                continue
            name = channel["attribute"].rsplit(".", 1)[-1].lower()
            keys = channel["curve"]["m_Curve"]
            t, y, incoming, outgoing = (np.array([k[key] for k in keys], float)
                                        for key in ("time", "value", "inSlope", "outSlope"))
            if len(t) == 1:
                channels[name] = np.full_like(times, y[0]/100.)
                continue
            i = np.clip(np.searchsorted(t, times)-1, 0, len(t)-2)
            dt = t[i+1]-t[i]
            s = np.clip((times-t[i])/dt, 0., 1.)
            h = s*s*(3-2*s)
            tangent = s*(1.-s)*dt*((1.-s)*outgoing[i]-s*incoming[i+1])
            channels[name] = (y[i]*(1-h)+y[i+1]*h+tangent)/100.
    else:
        clip = AnimationClip.load(path)
        fps = clip.fps
        channels = {k.lower(): clip.values[:, i] for i, k in enumerate(clip.curve_names)}
    if not any(k.lower() in channels for k in labels):
        raise ValueError("No matching facial channels")
    frames = len(next(iter(channels.values())))
    values = np.stack([channels.get(k.lower(), np.zeros(frames)) for k in labels], 1)
    if not frames or not np.isfinite(values).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid sample or frame rate")
    return AnimationClip(path.stem, fps, list(labels), np.clip(values, 0., 1.).astype("f4"))


def expression_probe(labels):
    """A three-second diagnostic. The first and last samples are neutral."""
    keys = [
        (0, {}),
        (5, dict(eyeBlinkLeft=1., eyeBlinkRight=1.)),
        (10, {}),
        (18, dict(mouthSmileLeft=.85, mouthSmileRight=.85, jawOpen=.48)),
        (23, dict(mouthSmileLeft=.85, mouthSmileRight=.85, jawOpen=.48)),
        (32, dict(jawOpen=.92)),
        (39, dict(jawOpen=.92, mouthClose=.92)),
        (43, dict(jawOpen=.92, mouthClose=.92)),
        (50, dict(jawOpen=.92)),
        (58, dict(jawOpen=.92, tongueOut=1.)),
        (64, dict(jawOpen=.92)),
        (72, {}),
    ]
    values = np.zeros((keys[-1][0]+1, len(labels)), dtype="f4")
    for (i, a), (j, b) in zip(keys, keys[1:]):
        x = np.linspace(0., 1., j-i+1)
        s = x*x*(3.-2.*x)
        for name in a.keys() | b.keys():
            values[i:j+1, labels.index(name)] = (1.-s)*a.get(name, 0.)+s*b.get(name, 0.)
    return AnimationClip("probe", 24., list(labels), values)


def timeline(rig, capture, motion=None):
    """Preserve the whole BVH playback, sampling expression channels at the same time."""
    if motion is None:
        return capture.fps, facial_inputs(rig, capture.values), None, None
    fps, path, angles = retarget_cmu(motion, rig)
    t = np.arange(len(path))*capture.fps/fps
    time = np.arange(capture.num_frames)
    curves = np.stack([np.interp(t, time, y) for y in capture.values.T], 1)
    return fps, facial_inputs(rig, curves), path, angles


@torch.inference_mode()
def evaluate(rig, frames, *, batch=24):
    _, curves, path, angles = frames
    device = rig.rest_t.device
    for start in range(0, len(curves), batch):
        sl = slice(start, start+batch)
        x = torch.as_tensor(curves[sl], device=device, dtype=torch.float32)
        kwargs = {}
        if angles is not None:
            dp = torch.zeros((len(x), *rig.rest_t.shape), device=device)
            dp[:, 0] = torch.as_tensor(path[sl], device=device)
            kwargs.update(external_joint_deltas_rot=torch.as_tensor(angles[sl], device=device),
                          external_joint_deltas_t=dp)
        state = rig(gui_controls=x, **kwargs)
        transforms = state.world_matrices@rig.inv_bind_matrices
        yield state.vertices.cpu().numpy(), transforms.cpu().numpy()


def inspect_motion(model, contacts, rig, frames, rows=None, *, meshes=None):
    n = len(model.body.archetype.vertices)
    names = rig.skeleton.joint_names
    tags = oral_asset()["tags"]
    groups = {k: n+np.flatnonzero((tags[:, 2] < .5) & ((tags[:, 0] >= .5) == i))
              for i, k in enumerate(("head", "jaw"))}
    neutral = rig.neutral_vertices.cpu().numpy()
    failures = {}
    drift = {key: 0. for key in groups}
    counts = {"mouth": 0, "skin": 0, "rigid": 0}
    index = 0
    # The HM08 midline from the inner lower-lip margin to the vermilion border.
    lip = [523, 493, 494, 513, 495, 496, 492]
    lengths = np.linalg.norm(np.diff(neutral[lip], axis=0), axis=1)
    gaps = {}
    stretch = 0.
    for vertices, matrices in evaluate(rig, frames):
        if not np.isfinite(vertices).all() or not np.isfinite(matrices).all():
            raise ValueError("Non-finite pose")
        if meshes is not None:
            meshes.append(vertices)
        ratio = np.linalg.norm(np.diff(vertices[:, lip], axis=1), axis=2)/lengths
        stretch = max(stretch, float(ratio.max()))
        error = np.zeros(len(vertices))
        for key, ids in groups.items():
            transform = matrices[:, names.index(key)]
            expected = neutral[ids]@transform[:, :3, :3].transpose(0, 2, 1)+transform[:, None, :3, 3]
            dist = np.linalg.norm(vertices[:, ids]-expected, axis=2).max(axis=1)*1000
            drift[key] = max(drift[key], float(dist.max()))
            error = np.maximum(error, dist)
        for xyz, err in zip(vertices, error):
            mouth = contacts(xyz[:n], xyz[n:])
            skin = int(model.count_crossings(xyz[:n]))
            counts["mouth"] += bool(mouth)
            counts["skin"] += int(skin > 0)
            counts["rigid"] += int(err > .002)
            if mouth or skin or err > .002:
                failures[index] = dict(mouth=mouth, skin=skin, rigid_mm=float(err))
            if rows:
                row = rows[index]
                if index in failures:
                    failures[index]["controls"] = row
                if row.get("mouthClose") == 1. and "jawOpen" in row and len(row) == 2:
                    # HM08 midline lip margins. Stress poses are in the unrotated head frame.
                    gaps[row["jawOpen"]] = float((xyz[520, 1]-xyz[523, 1])*1000)
            index += 1
    result = dict(frames=index, fps=frames[0], failed=len(failures), by_check=counts,
                  max_crown_error_mm=drift, max_lower_lip_edge_ratio=stretch, failures=failures)
    if gaps:
        result["closed_midline_gap_mm"] = gaps
    return result
