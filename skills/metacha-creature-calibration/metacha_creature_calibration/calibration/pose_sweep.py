"""Anatomical FK probes for a registered Y-up or Z-up humanoid. No helper inputs."""
import numpy as np
import torch
import warnings
from scipy.spatial.transform import Rotation

from ..rigger.aux_rig_transfer import _shortest_arc_rot


def _unit(v):
    return v/np.linalg.norm(v)


def _basis(axis, toward):
    a = _unit(axis)
    c = _unit(np.cross(a, toward))
    return np.column_stack([a, np.cross(c, a), c])


def samples(arch):
    """Yield (group, center joint, label, local delta angles) for the unmodified bind."""
    s = arch.skeleton
    Y, Z = np.eye(3)[1:]
    up, front = (Y, Z) if arch.up_axis == "Y" else (Z, -Y)
    left = np.cross(up, front)
    joint = s.joint_index

    def turn(axis, deg):
        return Rotation.from_rotvec(_unit(axis)*np.deg2rad(deg))

    def pose(group, name, label, rotations):
        delta = torch.zeros(s.num_joints, 3)
        for key, r in rotations.items():
            with warnings.catch_warnings():
                # Singular Euler representations are acceptable only if the
                # reconstructed matrix equals the intended FK rotation.
                warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
                angles = r.as_euler("xyz")
            if not np.allclose(Rotation.from_euler("xyz", angles).as_matrix(), r.as_matrix(), atol=1e-6):
                raise ValueError("Cannot represent probe rotation")
            delta[joint(key)] = torch.tensor(angles, dtype=delta.dtype)
        return group, joint(name), label, delta

    # Anatomical coverage based on character-rig-craft's shoulder/hip checks.
    # Elevation is measured from hanging, azimuth from forward towards lateral.
    shoulders = [(3, 90), (40, 170), (60, 0), (90, 0), (90, 45), (90, 90),
                 (150, 0), (150, 90), (43, -36), (90, -37), (128, -40)]
    hips = [("lift", 60, 0, 60), ("sit", 90, 6, 90), ("squat", 114, 13, 140),
            ("wide_squat", 111, 45, 130), ("cross_leg", 90, 52, 130),
            ("abduct", 60, 90, 0), ("diagonal", 80, 45, 45),
            ("extend", 25, 180, 0), ("kick_back", 25, 180, 90), ("adduct", 30, -45, 20)]

    def direction(elevation, azimuth, out):
        e, a = np.deg2rad([elevation, azimuth])
        return np.sin(e)*(front*np.cos(a)+out*np.sin(a))-up*np.cos(e)

    def bone(end):
        return _unit(s.rest_local_translations[joint(end)].astype(float))

    for side, sign in (("_l", 1), ("_r", -1)):
        out = sign*left
        arm, elbow, leg, knee = [base+side for base in ("upperarm", "lowerarm", "thigh", "calf")]
        for elevation, azimuth in shoulders:
            aim = direction(elevation, azimuth, out)
            swing = Rotation.from_matrix(_shortest_arc_rot(bone(elbow), aim))
            for twist in (0, -40, 40):
                yield pose("shoulder"+side, arm, f"e{elevation} a{azimuth} roll{twist}",
                           {arm: turn(aim, twist*sign)*swing})
        for label, elevation, azimuth, bend in hips:
            both = label in ("sit", "squat", "wide_squat", "cross_leg")
            if both and sign < 0:
                continue
            for twist in (0, -25, 25):
                rotations = {}
                for suffix, sense in ([("_l", 1), ("_r", -1)] if both else [(side, sign)]):
                    aim = direction(elevation, azimuth, sense*left)
                    toward = -sense*left if label == "cross_leg" else (-front if elevation < 40 or azimuth == 90 else -up)
                    swing = _basis(aim, toward) @ _basis(bone("calf"+suffix), -front).T
                    rotations["thigh"+suffix] = turn(aim, twist*sense)*Rotation.from_matrix(swing)
                    rotations["calf"+suffix] = turn(left, bend)
                yield pose("hip_pair" if both else "hip"+side, leg, f"{label} roll{twist}", rotations)
        for name, axis, angles in [
            (knee, left, (30, 60, 75, 90, 120, 150)),
            (elbow, -sign*up, (30, 65, 90, 115, 135)),
            ("foot"+side, left, (-25, 35)),
            ("hand"+side, up, (-40, 40)), ("hand"+side, front, (-25, 25)),
            ("clavicle"+side, sign*front, (-10, 20)),
        ]:
            for angle in angles:
                yield pose(name, name, f"{angle} deg", {name: turn(axis, angle)})
        for name, end in ((elbow, "hand"+side), (arm, elbow), (leg, knee)):
            for angle in (-60, 60):
                yield pose("twist"+side, name, f"roll{angle}", {name: turn(bone(end), sign*angle)})
        for name, end in ((arm, elbow), (leg, knee)):
            for step in range(8):
                theta = 2*np.pi*step/8
                axis = np.cos(theta)*out+np.sin(theta)*front
                r = turn(axis, 32)*turn(bone(end), 25*sign*np.sin(theta))
                yield pose("cone_"+name, name, f"arc{step*45}", {name: r})

    spine = [f"spine_0{i}" for i in range(1, 6)]
    for key in spine+["neck_01", "neck_02", "head"]:
        for angle in (-12, 12):
            yield pose("torso" if key in spine else "neck", key, f"flex{angle}", {key: turn(left, angle)})
    for axis, label in ((left, "bend"), (front, "tilt"), (up, "turn")):
        for angle in (-30, 30):
            yield pose("torso", "spine_04", f"{label}{angle}", {key: turn(axis, angle/5) for key in spine})
    yield pose("return", "pelvis", "rest", {})
