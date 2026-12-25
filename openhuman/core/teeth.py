"""Neutral controls for the registered MakeHuman hm08 oral asset."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np


@dataclass
class TeethProperties:
    """Dimensionless controls on the registered crowns, gums and jaw."""

    tooth_length: float = 0.0      # [-1, 1]
    tooth_spacing: float = 0.0     # [0, 1]
    upper_shift: float = 0.0       # [-1, 1] vertical upper arch offset
    lower_shift: float = 0.0       # [-1, 1] vertical lower arch offset
    overbite: float = 0.0          # [-1, 1] vertical overlap of upper over lower incisors
    overjet: float = 0.0           # [-1, 1] forward protrusion of upper over lower teeth
    worn_down: float = 0.0         # [0, 1] flattens biting edges
    polycanine: float = 0.0        # [0, 1] sharpens canine tips
    receding_gums: float = 0.0     # [0, 1] retracts gum line
    narrowness: float = 0.0        # [0, 1] narrows lateral dental arch width
    variation: float = 0.0         # [0, 1] subtle natural tooth height/angle irregularity

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "TeethProperties":
        fields = cls.__dataclass_fields__
        return cls(**{k: float(d[k]) for k in fields if k in d})

    def clone(self) -> "TeethProperties":
        return TeethProperties(**self.to_dict())


@lru_cache(maxsize=1)
def oral_asset():
    with np.load(Path(__file__).parent / "assets/hm08-mouth.npz") as data:
        result = dict(data)
    for a in result.values():
        a.setflags(write=False)
    return result


def registered_mouth(arch):
    """Only accept the exact oriented, ordered triangles used for the calibration."""
    if getattr(arch, "character_type", None) != "humanoid" or not hasattr(arch, "faces"):
        return False
    return sha256(np.asarray(arch.faces, dtype="<u4").tobytes()).hexdigest() == oral_asset()["topology"].item()


def mouth_transform(vertices):
    """Least-squares diagonal scale and translation over the registered inner walls."""
    asset = oral_asset()
    ref = asset["reference"].astype(float)
    target = vertices[asset["anchor_ids"]].astype(float)
    x, y = ref-ref.mean(0), target-target.mean(0)
    scale = (x*y).sum(0)/(x*x).sum(0)
    origin = target.mean(0)-scale*ref.mean(0)
    return dict(origin=origin.tolist(), scale=scale.tolist())


@lru_cache(maxsize=1)
def oral_lattice():
    """Rest-space linear RBF with an affine tail. Cache the map to a 6 mm grid."""
    from scipy.interpolate import RBFInterpolator
    a = oral_asset()
    reference = a["field_rest"].astype(float)
    lo = a["vertices"].min(0).astype(float) - .003
    span = a["vertices"].max(0) + .003 - lo
    cells = np.ceil(span/.006).astype(int)
    step = span / cells
    grid = np.indices(cells+1).reshape(3, -1).T * step + lo
    interpolate = RBFInterpolator(reference, np.eye(len(reference)), kernel="linear", degree=1)
    return dict(origin=lo.tolist(), step=step.tolist(), shape=(cells+1).tolist()), interpolate(grid).astype("<f4")


def mouth_field(vertices, frame):
    """Evaluate only identity edits. An animated tongue must never pull the teeth."""
    a = oral_asset()
    local = (vertices[a["field_ids"]] - frame["origin"]) / frame["scale"]
    grid, weights = oral_lattice()
    samples = weights @ (local-a["field_rest"]).astype("<f4")
    return samples.reshape(*grid["shape"], 3)


def fit_mouth(points, vertices, frame):
    from scipy.ndimage import map_coordinates
    grid, _ = oral_lattice()
    field = mouth_field(vertices, frame)
    at = ((points-grid["origin"])/grid["step"]).T
    offset = np.stack([map_coordinates(layer, at, order=1, mode="nearest") for layer in np.moveaxis(field, -1, 0)], 1)
    return (points+offset)*frame["scale"] + frame["origin"]


def build_anatomical_teeth_for_head(head_vertices, joint_positions, joint_names):
    """Compatibility adapter for the legacy standalone two-part head/jaw evaluator."""
    asset = oral_asset()
    lip_ids = [i for i, name in enumerate(joint_names) if "oris" in name.lower()]
    if lip_ids:
        center = joint_positions[lip_ids].mean(0)
    else:
        lo, hi = head_vertices.min(0), head_vertices.max(0)
        center = lo + (hi-lo)*[.5, .29, .93]
    vertices = (asset["vertices"] - [0., 1.451, .152] + center).astype(np.float32)
    faces = asset["faces"].astype(np.int32)
    tags = asset["tags"]
    lower = tags[:, 0] >= .5
    result = {}
    for name, mask in (("teeth_upper", ~lower), ("teeth_lower", lower)):
        # Split only for the old two-bone interface. The Studio retains the continuous palate.
        indices, local = np.unique(faces[mask[faces].sum(1) >= 2], return_inverse=True)
        local_tags = np.column_stack([tags[indices], asset["vertices"][indices]])
        result[name] = vertices[indices], local.reshape(-1, 3).astype(np.int32), local_tags
    return result


def deform_teeth_vertices(base_verts: np.ndarray, meta: np.ndarray, props: TeethProperties,
                          is_upper: bool | None = None) -> np.ndarray:
    """Apply neutral edits without rebuilding crowns or changing the authored topology."""
    v = base_verts.astype(np.float32).copy()
    jaw, height, gum, index = meta[:, :4].T
    if is_upper is not None:
        jaw = np.full_like(jaw, 0. if is_upper else 1.)
    sign = 2*jaw-1
    crown = gum < .5
    if props.tooth_spacing:
        # Different centers for all 32 teeth, including opposing pairs on the two arches.
        part = (index+16*(jaw > .5)).astype(int)
        for i in np.unique(part[crown]):
            sel = (part == i) & crown
            center = v[sel].mean(0)
            v[sel] -= (v[sel]-center)*[.19*props.tooth_spacing, 0., .16*props.tooth_spacing]
    # The attached mucosa and palate follow the inner mouth. Deform the free
    # gingival margin and the crowns, tapering displacement towards those attachments.
    x, y, z = (meta[:, 4:7] if meta.shape[1] == 7 else base_verts).T
    def ramp(t):
        t = np.clip(t, 0., 1.)
        return t*t*(3.-2.*t)
    anterior = ramp((z-.107)/.028)
    radius = np.hypot(x, np.maximum(z-.106, 0.))
    labial = ramp((radius-.026)/.006)
    upper_margin = ramp((1.465-y)/.006)
    lower_margin = ramp((y-1.442)/.004)
    margin = labial*ramp((.036-radius)/.004)*((1.-jaw)*upper_margin + jaw*lower_margin)
    mobile = np.where(crown, 1., margin)
    v[:, 0] -= (v[:, 0]-base_verts[:, 0]+x)*.05*props.narrowness*labial
    # The incisal tip travels less than the cervical edge, preserving occlusion.
    change = (.00125*height-.001)*props.tooth_length
    change -= .0015*props.worn_down*height**2
    change += .0009*props.polycanine*(np.abs(index-7.5) == 2.5)*height**2
    change -= .00125*props.receding_gums*gum
    phase = index*2.7+jaw*1.4
    change += .00042*np.sin(phase)*height**2*props.variation
    offset = .0006*((1.-jaw)*props.upper_shift + jaw*props.lower_shift)
    v[:, 1] += mobile*(sign*change + offset + sign*.00031*props.overbite*(.3+.7*anterior))
    v[:, 2] -= (height + .2*gum*margin)*sign*.0007*props.overjet*anterior
    return v


def bite_clearance(vertices, faces, tags):
    """Smallest upward separation of the opposing crowns along the jaw axis, in metres."""
    jaw, _, gum, _ = tags[faces[:, 0]].T
    upper = vertices[faces[(gum < .5) & (jaw < .5)]].astype(float)
    lower = vertices[faces[(gum < .5) & (jaw > .5)]].astype(float)
    # Keep only pairs with overlapping XZ projections and an upper bite surface below the lower one.
    # The two dental arches have equal, ordered sets of teeth. At each position
    # candidates arise on the opposite tooth or one of its two immediate neighbors.
    order = tags[faces[:, 0], 3]
    upper = upper[np.argsort(order[(gum < .5) & (jaw < .5)])].reshape(16, -1, 3, 3)
    lower = lower[np.argsort(order[(gum < .5) & (jaw > .5)])].reshape(16, -1, 3, 3)
    candidates = []
    umin = upper.min(2)
    lmax = lower.max(2)
    for k in range(16):
        lo, hi = max(k-1,0), min(k+2,16)
        keep = umin[k,:,1] < lmax[lo:hi,:,1].max()
        if not keep.any():
            continue
        v = upper[k,keep]
        w = lower[lo:hi][lmax[lo:hi,:,1] > umin[k,:,1].min()]
        al, ah = v.min(1), v.max(1)
        bl, bh = w.min(1), w.max(1)
        valid = al[:,None,1] < bh[:,1]
        for axis in (0,2):
            valid &= (al[:,None,axis] <= bh[:,axis]) & (ah[:,None,axis] >= bl[:,axis])
        i,j = np.nonzero(valid)
        if len(i):
            candidates.append((v[i], w[j]))
    if not candidates:
        return 0.
    u, l = (np.concatenate(parts) for parts in zip(*candidates))
    # Separating axes include both face normals and all nine pairs of edges.
    # The six vertical planes reject pairs whose XZ bounding boxes only touch.
    e = np.roll(u, -1, 1)-u
    f = np.roll(l, -1, 1)-l
    axes = np.concatenate([np.cross(e[:, :1], e[:, 1:2]), np.cross(f[:, :1], f[:, 1:2]),
                           np.cross(e[:, :, None], f[:, None, :]).reshape(-1, 9, 3),
                           np.cross(np.concatenate([e, f], 1), [0., 1., 0.])], 1)
    axes[axes[:, :, 1] < 0] *= -1
    p = u @ axes.transpose(0, 2, 1)
    q = l @ axes.transpose(0, 2, 1)
    delta = q.max(1)-p.min(1)
    y = axes[:, :, 1]
    vertical = y < 1.e-14
    separated = (vertical & ((delta < 0) | (p.max(1) < q.min(1)))).any(1)
    gap = np.divide(delta, y, where=~vertical, out=np.full_like(delta, np.inf))
    return float(gap[~separated].min(1).max(initial=0.))


def articulated_mouth(props):
    """Keep the roots embedded and separate touching incisal surfaces symmetrically."""
    a = oral_asset()
    tags = a["tags"]
    v = deform_teeth_vertices(a["vertices"], tags, props)
    gap = bite_clearance(v, a["faces"], tags)
    if gap:
        gap += 1.e-5
        v[:, 1] += (.5-tags[:, 0])*(1.-tags[:, 2])*gap
    return v, gap
