"""Compile ANny's 52 measured face-unit targets against a reviewed head/teeth binding."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from openhuman.calibration.checks import fingerprint
from openhuman.calibration.identity import spatial_filter
from openhuman.core.teeth import oral_asset


def reviewed(path):
    report, review = (json.loads((path / name).read_text(encoding="utf8")) for name in ("report.json", "review.json"))
    digest = fingerprint(*[np.frombuffer((path / name).read_bytes(), dtype=np.uint8)
                           for name in ("head_binding.npz", "binding.png")])
    if (report.get("format") != "metacha.head-binding/1" or report["status"] != "REVIEW"
            or report["snapshot"] != digest or review["report"] != fingerprint(report)
            or review["status"] != "PASS" or not review["evidence"].strip()):
        raise ValueError("Missing or stale head binding approval")
    with np.load(path / "head_binding.npz", allow_pickle=False) as packet:
        binding = dict(packet)
    if binding["mouth"].item() != fingerprint(oral_asset()):
        raise ValueError("Mismatched oral asset")
    return binding


def source_targets(binding):
    import anny
    import torch
    with torch.no_grad():
        model = anny.Anny(topology="anny-full", rig="makehuman", phenotypes="all", facial_actions="all")
        names = list(model.facial_action_labels)
        base = model()["rest_vertices"]
        posed = model(facial_actions=torch.eye(len(names)))["rest_vertices"]
    ids = binding["retained"]
    if not np.array_equal(ids, np.unique(model.faces.cpu().numpy())):
        raise ValueError("Face-unit vertex correspondence changed")
    delta = (posed-base).cpu().numpy()[:, :, [0, 2, 1]].astype("f4")
    delta[:, :, 2] *= -1
    delta[np.abs(delta) < 1.e-6] = 0
    return names, delta[:, ids], delta[:, 14992:15060]


def ease(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def rigid_motion(points, change, pivot):
    """Least-squares rigid transform in a joint-centred frame."""
    src = points.astype(float) - pivot
    dst = src+change
    r, _ = Rotation.align_vectors(dst-dst.mean(0), src-src.mean(0))
    return np.r_[dst.mean(0)-r.apply(src.mean(0)), r.as_euler("xyz")]


def calibrate(binding, names, delta, helpers):
    a = oral_asset()
    v = binding["reference"].astype(float)
    jaw = binding["joints"][3]
    teeth = a["vertices"]
    tongue = np.unique(a["tongue"])
    eyes = [np.flatnonzero(binding["skin"][:, i] > .99) for i in (1, 2)]
    motion = np.zeros((len(names), 3, 6))
    for i, name in enumerate(names):
        if name.startswith("jaw"):
            motion[i, 2] = rigid_motion(binding["helpers"], helpers[i], jaw)
        if name.startswith("eyeLook"):
            for side, idx in enumerate(eyes):
                motion[i, side, 3:] = rigid_motion(v[idx], delta[i, idx], binding["joints"][side+1])[3:]
    # Project the opening example onto the measured hinge trajectory. At the inner
    # wall the distances to both arches disambiguate which tissue follows the mandible.
    def trajectory(i):
        t = motion[i, 2]
        return Rotation.from_euler("xyz", t[3:]).apply(v-jaw)+jaw+t[:3]-v
    opened = names.index("jawOpen")
    axis = trajectory(opened)
    fraction = (delta[opened]*axis).sum(1)/np.maximum((axis*axis).sum(1), 1.e-10)
    upper, lower = (cKDTree(teeth[m]).query(v)[0] for m in (a["tags"][:, 0] < .5, a["tags"][:, 0] >= .5))
    distance = np.minimum(upper, lower)
    blend = ease((distance-.003)/.014)
    hinge = (1-blend)*upper**4/(upper**4+lower**4)+blend*ease(fraction)
    hinge[tongue] = 1.
    area = (v[:, 1] > jaw[1]-.085) | (np.linalg.norm(delta, axis=2).max(0) > 1.e-5)
    area[np.concatenate([tongue, *eyes])] = False
    op = spatial_filter(v[area], .004)
    residual = np.zeros_like(delta)
    smooth = op @ delta[:, area].transpose(1, 0, 2).reshape(area.sum(), -1)
    residual[:, area] = smooth.reshape(area.sum(), -1, 3).transpose(1, 0, 2)
    # In front of the incisors, lip motion in the opening target is more
    # informative than nearest-arch distance. Blend the two estimates in
    # displacement space, tapering at the gingival attachment.
    x, y, z = v.T
    tips = teeth[(a["tags"][:, 0] < .5) & (a["tags"][:, 2] < .5)]
    depth, bite = tips[:, 2].max(), tips[:, 1].min()
    front = ease((z-depth+.014)/.018)
    mobile = ease((distance-.003)/.010)
    mobile[tongue] = 1.
    lip_hinge = ease((distance-.002)/.003)
    lip_hinge = lip_hinge*ease(fraction)+(1-lip_hinge)*upper**4/(upper**4+lower**4)
    hinge_mix = (1-front)*hinge + front*lip_hinge
    hinge_mix[tongue] = 1.
    lip_open = (delta[opened]-lip_hinge[:, None]*axis)*ease((distance-.001)/.005)[:, None]
    lift = ease((z-depth+.016)/.014)*ease((y-bite+.012)/.012)
    # The upper lip rolls off the incisors during a smile. The mucosal
    # attachment remains fixed. All distances are on the HM08 reference in m.
    roll = (ease((y-bite+.01)/.010)*ease((bite+.025-y)/.02)
            * ease((z-depth+.001)/.007)*ease((.034-np.abs(x))/.012))
    for i, name in enumerate(names):
        if name.startswith("eyeBlink"):
            residual[i] = 0.  # Calibrated to the current eyelid aperture at bind time.
        if name.startswith("jaw"):
            residual[i] = delta[i]-hinge[:, None]*trajectory(i)
            residual[i, tongue] = 0.
            if name in ("jawLeft", "jawRight"):
                lateral = motion[i, 2, 0]
                residual[i, tongue, 0] = -.75*lateral*ease((np.sign(lateral)*x[tongue]+.003)/.019)
        if name == "tongueOut":
            residual[i, tongue] = delta[i, tongue]
            # The blade rises over the lower incisal edge and narrows towards the tip.
            residual[i, tongue, 1] += .008*ease((z[tongue]-.073)/.044)
            residual[i, tongue, 0] -= .16*x[tongue]*ease((z[tongue]-.078)/.052)
        if name.startswith(("mouthSmile", "mouthUpperUp")):
            # Permit tangential sliding while limiting motion into the arch.
            residual[i] *= mobile[:, None] + ((1-mobile)*lift)[:, None]*[1.2, 1., .35]
            if name.startswith("mouthSmile"):
                side = 1. if name.endswith("Left") else -1.
                residual[i, :, 1] += .0035*roll*ease((.023+side*x)/.046)
        else:
            residual[i] *= mobile[:, None]
    residual[opened] += front[:, None]*(lip_open-residual[opened])
    residual[opened, tongue] = 0.
    # Share the lower arch motion through the thickness of the cheek. A different
    # interpolation on either side lets the mucosa overtake the outer surface.
    support = (.6*ease((.025-lower)/.022)*ease((bite+.003-y)/.016)
               * ease((np.abs(x)-.005)/.010)*ease((z-depth+.051)/.034))
    support[tongue] = 0.
    hinge = hinge_mix+(1-hinge_mix)*support
    for i, name in enumerate(names):
        if name.startswith("jaw"):
            residual[i] *= (1-support)[:, None]
        if name.startswith("mouthSmile"):
            attachment = .3*lift*ease((.006-distance)/.005)
            residual[i] *= ((1-support)*(1-attachment))[:, None]
    # The source lip seal is authored on the open-mouth target. Keep that
    # combined surface in the lip band and leave the gum attachments untouched.
    closed = names.index("mouthClose")
    seal = ease((z-depth+.019)/.020)*ease((y-bite+.017)/.015)
    seal[tongue] = 0.
    combined = delta[opened]+delta[closed]
    # Continue the lip margin translation through the labiomental fold. The inner
    # lining has a separate attachment to the mandible and must not follow this roll.
    fold = (1.-seal)*ease((z-depth+.009)/.017)*ease((y-bite+.046)/.033)*ease((bite-y)/.004)
    fold[np.unique(a["cavity"])] = 0.
    fold[tongue] = 0.
    residual[closed] = seal[:, None]*(combined-residual[opened])
    residual[closed] += fold[:, None]*(combined[523]-residual[opened])
    seal += fold
    residual[closed, :, 2] += seal*(.001+.018*(1.-seal))
    tip = np.zeros_like(v)
    tip[tongue, 1] = .024*ease((z[tongue]-.075)/.044)
    for idx in eyes:
        residual[:, idx] = 0.
        hinge[idx] = 0.
    return dict(controls=names, motion=motion.astype("f4"), hinge=hinge.astype("f4"), residual=residual,
                seal=seal.astype("f4"), tip=tip.astype("f4"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binding = reviewed(args.reviewed)
    columns = calibrate(binding, *source_targets(binding))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **binding, **columns)
    print(args.out, len(columns["controls"]), "expressions,", len(binding["names"]), "weighted head joints")
