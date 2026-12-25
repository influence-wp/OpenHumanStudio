"""Semantic expression curves for registered identity meshes. No pose correctives."""
from dataclasses import dataclass

import numpy as np

from ..calibration.identity import spatial_filter
from ..calibration.smal import rotate_jaw
from ..calibration.smal_eyes import HALF, ROWS, eye_rows


def _anny_targets(arch, base):
    import anny
    import torch

    with torch.no_grad():
        source = anny.Anny(rig="anny", local_changes="all", phenotypes="all", facial_actions="all")
        labels = list(source.facial_action_labels)
        neutral = source()["rest_vertices"]
        posed = source(facial_actions=torch.eye(len(labels)))["rest_vertices"]
        # Exact shared body indices. ANny coordinates are Blender Z-up.
        dv = (posed-neutral)[:, arch.body_vertex_indices].cpu().numpy()[:, :, [0, 2, 1]]
        dv[:, :, 2] *= -1
    original = dv.astype(np.float32)
    skin = arch.default_skin_weights[:, 0] > .5
    op = spatial_filter(base, .003)[:, skin]
    filtered = op @ original[:, skin].transpose(1, 0, 2).reshape(skin.sum(), -1)
    filtered /= np.maximum(op.sum(1).A, 1e-10)
    targets = filtered.reshape(len(base), -1, 3).transpose(1, 0, 2).astype(np.float32)
    targets[:, ~skin] = original[:, ~skin]
    for i, name in enumerate(labels):
        if name.startswith("eyeBlink"):
            targets[i] = 0  # The contact target depends on the edited lid aperture.
        elif name in ("jawOpen", "mouthClose", "tongueOut"):
            targets[i] = original[i]
        if name == "tongueOut":
            moving = np.linalg.norm(original[i], axis=1) > 1e-6
            targets[i, moving, 1] += .004
    return dict(zip(labels, targets))


def _smal_targets(arch, base):
    """Author local shapes in the calibrated target frame, without copying human indices."""
    targets = {}
    marks = arch.landmarks
    width = np.linalg.norm(base[marks["eye_l"]] - base[marks["eye_r"]])

    def bell(key, radii):
        d = (base-base[marks[key]]) / (width*np.asarray(radii))
        return np.exp(-.5*(d*d).sum(1))[:, None]

    def bind(name, w, direction):
        targets[name] = (width*w*np.asarray(direction)).astype(np.float32)

    jaw = arch.default_skin_weights[:, 1:2]
    muzzle = bell("muzzle", [.46, .33, .50])
    bridge = bell("nose_bridge", [.38, .38, .32])
    tip = bell("nose_tip", [.47, .36, .36])
    upper = muzzle * (1-jaw)
    bind("jawOpen", jaw, [0, 0, 0])  # Hinge, evaluated after identity edits.
    bind("jawForward", jaw, [0, 0, .055])
    bind("mouthClose", muzzle, [0, 0, 0])
    bind("mouthPucker", muzzle, [0, 0, .08])
    bind("mouthFunnel", tip, [0, 0, .06])
    bind("browInnerUp", bridge, [0, .073, .02])
    for side, tag, sign in (("Left", "_l", 1.), ("Right", "_r", -1.)):
        brow = bell("brow"+tag, [.22, .18, .23])
        cheek = bell("cheek"+tag, [.29, .37, .32])
        corner = bell("corner"+tag, [.22, .26, .36])
        nostril = tip*np.clip(sign*base[:, :1]/(.22*width), 0, 1)
        ear = bell("ear"+tag, [.25, .34, .24])
        bind("eyeBlink"+side, brow, [0, 0, 0])
        bind("eyeSquint"+side, cheek, [0, .035, .007])
        bind("eyeWide"+side, brow, [0, .028, 0])
        bind("browOuterUp"+side, brow, [0, .088, -.025])
        bind("browDown"+side, brow, [-.025*sign, -.057, .035])
        bind("cheekSquint"+side, cheek, [.033*sign, .069, .015])
        bind("jaw"+side, jaw, [.040*sign, 0, 0])
        bind("noseSneer"+side, nostril, [sign*.018, .069, -.030])
        bind("mouthSmile"+side, corner, [sign*.051, .087, -.098])
        bind("mouthFrown"+side, corner, [0, -.075, .015])
        bind("mouthDimple"+side, corner, [-sign*.026, .018, -.065])
        bind("mouthStretch"+side, corner, [sign*.05, 0, -.098])
        bind("mouth"+side, muzzle, [.070*sign, 0, 0])
        bind("mouthUpperUp"+side, nostril*upper, [0, .085, 0])
        bind("mouthLowerDown"+side, corner*jaw, [0, -.088, 0])
        bind("earBack"+side, ear, [sign*.056, -.079, -.17])
        bind("earUp"+side, ear, [sign*.03, .17, .017])
        bind("cheekPuff"+side, cheek, [sign*.085, 0, .016])
    targets["cheekPuff"] = targets.pop("cheekPuffLeft") + targets.pop("cheekPuffRight")
    return targets


def _blink_anny(v, arch, lid, amount, head=0):
    """Narrow the measured palpebral aperture monotonically. Preserve both eye surfaces."""
    medial, lateral, top, bottom = v[lid]
    width = np.linalg.norm(lateral - medial)
    axis = np.sign(lateral[0]-medial[0])
    dx = axis*(v[:, 0] - medial[0])
    y, z = v[:, 1], v[:, 2]
    mid = (top[1]+bottom[1])*.5
    half = (top[1]-bottom[1])*.5 + .014*width
    if width <= 0 or half <= 0:
        raise ValueError("Invalid eyelid anchors")
    t = np.clip((z - lateral[2] + .63*width)/(.43*width), 0, 1)
    mask = t*t*(3 - 2*t)
    mask *= np.clip((np.minimum(dx, axis*(lateral[0]-v[:, 0]))+.235*width)/(.315*width), 0, 1)
    mask *= np.exp(-(np.maximum(np.abs(y-mid) - half, 0)/(.435*width))**2)
    mask[arch.default_skin_weights[:, head] < .5] = 0
    dy = amount*mask*(-.48*half - np.clip(y-mid, -half, half))
    v[:, 2] += .4*dy*(2*mid-2*y-dy)/(1.22*width)
    v[:, 1] += dy


def _blink_smal(v, start, amount):
    """Move both eyelids across the curved cap, preserving the shared eye corners."""
    rows = start + eye_rows()[:, 1:-1]
    seam = v[rows[round(.62*ROWS)]]
    taper = np.ones((1, HALF-1, 1), dtype=v.dtype)
    taper[:, (0, -1)] = .78
    delta = amount*taper*(seam - v[rows])
    v[rows] += delta
    for i in (0, -1):
        v[rows[i]-2*HALF] += .56*delta[i]
        v[rows[i]-4*HALF] += .19*delta[i]


@dataclass
class FacialTransfer:
    profile: str
    names: list
    deltas: np.ndarray
    anchors: np.ndarray

    @classmethod
    def build(cls, patch_model):
        a = patch_model.archetype
        base = patch_model.base_packed[patch_model.num_joints:].detach().cpu().numpy()
        if a.name == "metacha_anny_head":
            targets = _anny_targets(a, base)
            # The orbital landmarks refer to the full ANny topology, not a crop ordering.
            left = np.array([np.flatnonzero(a.body_vertex_indices == i)[0]
                             for i in (13333, 13345, 13320, 13338)])
            anchors = np.stack([left, a.symmetry_vertex_map[left]])
            profile = "anny"
        elif a.name == "metacha_smal_head":
            targets = _smal_targets(a, base)
            anchors = np.array([a.landmarks["orbit_l"], a.landmarks["orbit_r"]])
            profile = "smal"
        else:
            return None
        return cls(profile, list(targets), np.stack(list(targets.values())), anchors)

    def save(self, path):
        np.savez_compressed(path, profile=self.profile, names=self.names,
                            deltas=self.deltas, anchors=self.anchors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data["profile"]), data["names"].tolist(), data["deltas"], data["anchors"])

    def evaluate(self, arch, neutral, curves):
        values = {name.removeprefix("CTRL_"): float(np.clip(x, 0, 1)) for name, x in curves.items()}
        if not all(np.isfinite(x) for x in values.values()):
            raise ValueError("Non-finite expression weights")
        close = values.get("mouthClose", 0.)
        opening = values.get("jawOpen", 0.)
        if self.profile == "anny":
            # The tongue can pass the lips only when the aperture is open.
            tongue = values.get("tongueOut", 0.) * (1-close)
            values["tongueOut"] = tongue
            opening = values["jawOpen"] = max(opening, .75*tongue)
        values["mouthClose"] = min(close, opening)
        weights = np.array([values.get(k, 0.) for k in self.names], dtype=np.float32)
        v = neutral + (weights @ self.deltas.reshape(len(weights), -1)).reshape(-1, 3)
        if self.profile == "smal" and opening:
            v = rotate_jaw(v, v[arch.landmarks["jaw_pivot"]], arch.default_skin_weights[:, 1],
                           .48*opening*(1-close))
        for i, side in enumerate(("Left", "Right")):
            amount = values.get("eyeBlink"+side, 0.)
            if self.profile == "smal":
                amount += .53*values.get("eyeSquint"+side, 0.) - .15*values.get("eyeWide"+side, 0.)
                if amount:
                    _blink_smal(v, self.anchors[i], min(.978, amount))
            elif amount:
                _blink_anny(v, arch, self.anchors[i], .972*amount)
        return v
