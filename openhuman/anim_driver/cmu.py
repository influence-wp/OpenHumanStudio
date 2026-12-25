"""Retarget the CMU ZYX BVH release with a leading calibration frame to ANny."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read_bvh(path):
    header, motion = Path(path).read_text(encoding="utf-8-sig").split("MOTION", 1)
    names, offsets, parents, stack = [], [], [], []
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key in ("ROOT", "JOINT"):
            names.append(parts[1])
            parents.append(stack[-1] if stack else -1)
            current = len(names)-1
        elif key == "End":
            current = None
        elif key == "{":
            stack.append(current)
        elif key == "}":
            stack.pop()
        elif key == "OFFSET" and stack[-1] is not None:
            offsets.append(list(map(float, parts[1:])))
        elif key == "CHANNELS":
            expected = ["Zrotation", "Yrotation", "Xrotation"]
            if stack[-1] == 0:
                expected = ["Xposition", "Yposition", "Zposition"]+expected
            if parts[2:] != expected:
                raise ValueError("Expected CMU ZYX BVH channels")
    size, step, values = motion.strip().split("\n", 2)
    count = int(size.split(":")[1])
    seconds = float(step.split(":")[1])
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid BVH frame period")
    fps = 1./seconds
    poses = np.fromstring(values, sep=" ").reshape(count, 3+3*len(names))
    if count < 2 or not np.isfinite(poses).all():
        raise ValueError("Invalid BVH samples")
    rotations = Rotation.from_euler("ZYX", poses[:, 3:].reshape(-1, 3), degrees=True)
    r = rotations.as_matrix().reshape(count, len(names), 3, 3)
    p = np.empty((count, len(names), 3))
    p[:, 0] = poses[:, :3] + offsets[0]
    for i, j in enumerate(parents[1:], 1):
        p[:, i] = p[:, j]+r[:, j]@offsets[i]
        r[:, i] = r[:, j]@r[:, i]
    return fps, dict(zip(names, p.transpose(1, 0, 2))), dict(zip(names, r.transpose(1, 0, 2, 3)))


def _clearance(rig, side, sign, pivot, axis, fraction):
    """Arm clearance in the target bind pose, accounting for its two humerus links."""
    names = rig.skeleton.joint_names
    v = rig.neutral_vertices.detach().cpu().numpy()
    w = rig.skin_weights.detach().cpu().numpy()
    torso = w[:, [k.startswith("spine") for k in names]].sum(1) > .5
    arm = w[:, [names.index(k+side) for k in ("upperarm01", "upperarm02", "lowerarm01")]].sum(1) > .5
    length = np.linalg.norm(axis)
    along = (v-pivot)@axis/length**2
    ring = arm & (np.abs(along-.5) < .15)
    radius = np.percentile(np.linalg.norm(v[ring]-pivot-along[ring, None]*axis, axis=1), 85)
    chest = torso & (np.abs(v[:, 1]-pivot[1]+.55*length) < .16*length)
    reach = (sign*(v[chest, 0]-pivot[0])).max()+1.32*radius
    rest_angle = np.arctan2(sign*axis[0], -axis[1])
    offset = fraction*length*np.sin((1.-fraction)*rest_angle)
    return np.arctan2(max(0., reach-offset), length*(1.-fraction))


def _distribute(local, rig, rest):
    """Map each captured segment onto two weighted links without changing lengths."""
    names = rig.skeleton.joint_names
    for side, sign in ((".L", 1.), (".R", -1.)):
        for limb, tip in (("arm", "wrist"), ("leg", "foot")):
            keys = [part+limb+end+side for part in ("upper", "lower") for end in ("01", "02")]
            i, p, j, q = (names.index(k) for k in keys)
            pivot, mid, end = (rest[k] for k in keys[:3])
            axis = end-pivot
            fraction = np.linalg.norm(mid-pivot)/np.linalg.norm(axis)
            segment = Rotation.from_euler("xyz", local[:, i])
            if limb == "arm":
                clearance = _clearance(rig, side, sign, pivot, axis, fraction)
                segment = Rotation.from_euler("z", sign*clearance)*segment
            proximal = Rotation.from_rotvec(fraction*segment.as_rotvec())
            if limb == "leg":
                # Keep a share of the bind-pose stance proportional to the
                # proximal link. Compensate at the ankle to preserve foot pitch.
                foot = names.index(tip+side)
                stance = rest[tip+side]-pivot
                spread = np.arctan2(stance[0], np.linalg.norm(axis))
                proximal = Rotation.from_euler("z", spread)*proximal
                sway = Rotation.from_euler("z", fraction*np.arctan2(stance[0], -stance[1]))
                before = segment*Rotation.from_euler("xyz", local[:, j])
                segment = sway*segment
                local[:, foot] = (before.inv()*sway.inv()*before*
                                  Rotation.from_euler("xyz", local[:, foot])).as_euler("xyz")
            # Split flexion on either side of the elbow and knee. The factors
            # compose to the incoming rotation exactly, in rotation-vector space.
            bend = Rotation.from_euler("xyz", local[:, j]).as_rotvec()
            share = np.clip((np.linalg.norm(bend, axis=1)-.25)/.6, 0., 1.)[:, None]
            share /= 3. if limb == "arm" else 6.
            adjacent = Rotation.from_rotvec(share*bend)
            local[:, i] = proximal.as_euler("xyz")
            local[:, p] = (proximal.inv()*segment*adjacent).as_euler("xyz")
            local[:, j] = Rotation.from_rotvec((1.-2*share)*bend).as_euler("xyz")
            local[:, q] = adjacent.as_euler("xyz")


def _hands(local, names, rest, rotations):
    """Retarget the two available hand markers, without inventing per-finger tracking."""
    def unit(v):
        return v/np.linalg.norm(v)

    for side, src, sign in ((".L", "Left", 1.), (".R", "Right", -1.)):
        hand = rotations[src+"Hand"]

        def marker(key, axis):
            # Angular excursion relative to the moving palm, excluding axial twist.
            directions = (hand.swapaxes(-1, -2)@rotations[key])@unit(np.asarray(axis))
            return np.arccos(np.clip(directions[1:]@directions[0], -1., 1.))

        flexion = marker(src+"FingerBase", [sign, 0., 0.])
        thumb = marker(src[0]+"Thumb", [sign, 0., 1.])
        forward = rest["finger3-1"+side]-rest["wrist"+side]
        across = rest["finger2-1"+side]-rest["finger5-1"+side]
        palm = -sign*unit(np.cross(across, forward))
        for k in range(1, 6):
            base = rest[f"finger{k}-1"+side]
            axis = unit(np.cross(rest[f"finger{k}-2"+side]-base, palm))
            angle = .5*thumb if k == 1 else flexion
            for link, share in enumerate((.45, .35, .2), 1):
                index = names.index(f"finger{k}-{link}"+side)
                local[:, index] = Rotation.from_rotvec(share*angle[:, None]*axis).as_euler("xyz")


def _contacts(rig, local, distribute):
    """Measure floor contact and a constant shoulder offset over the entire clip."""
    import torch
    from ..core.skinning import forward_kinematics, lbs

    names = rig.skeleton.joint_names
    def region(prefix, suffix=""):
        bones = [k.startswith(prefix) and k.endswith(suffix) for k in names]
        return rig.skin_weights[:, bones].sum(1) > .5

    feet = region(("foot.", "toe"))
    sides = (".L", ".R") if distribute else ()
    hands = {s: region(("finger", "metacarpal"), s) for s in sides}
    legs = {s: region("upperleg", s) for s in sides}
    selected = feet.clone()
    for s in sides:
        selected |= hands[s] | legs[s]
    v, w = rig.neutral_vertices[selected], rig.skin_weights[selected]
    out = []
    clearance = {s: v.new_zeros(()) for s in sides}
    # Sample spacing differs by an order of magnitude between the two meshes.
    # Cover a thigh vertex interval and leave a fingertip vertex interval free.
    def spacing(selection):
        p = rig.neutral_vertices[selection]
        dist = torch.cdist(p, p)
        dist.fill_diagonal_(float("inf"))
        return dist.amin(1).median()
    intervals = {s: (spacing(legs[s]), spacing(hands[s])) for s in sides}
    with torch.no_grad():
        for start in range(0, len(local), 24):
            r = torch.as_tensor(local[start:start+24], device=v.device)
            world = forward_kinematics(rig.rest_t.expand_as(r), r, rig.skeleton.parent_indices)
            xyz = lbs(v.expand(len(r), -1, -1), w, world, rig.inv_bind_matrices)
            out.append(xyz[:, feet[selected], 1].amin(1).cpu().numpy())
            for s in sides:
                i = names.index("upperarm01"+s)
                shoulder = world[:, i, :3, 3]
                parent = world[:, rig.skeleton.parent_indices[i], :3, :3]
                # A local roll changes only azimuth. Compare hand and thigh points
                # at the same radius and depth in the shoulder frame.
                relative = (xyz-shoulder[:, None])@parent
                radial = torch.linalg.norm(relative[:, :, :2], dim=2)
                rz = torch.stack((radial, relative[:, :, 2]), dim=2)
                phi = torch.atan2((1 if s == ".L" else -1)*relative[:, :, 0], -relative[:, :, 1])
                h, t = hands[s][selected], legs[s][selected]
                distance = torch.cdist(rz[:, h], rz[:, t])
                radius, margin = intervals[s]
                gap = phi[:, None, t]-phi[:, h, None]+margin/radial[:, h, None]
                needed = gap.masked_fill_(distance > radius, 0.).amax()
                clearance[s] = torch.maximum(clearance[s], needed)
    for s, angle in clearance.items():
        i = names.index("upperarm01"+s)
        roll = Rotation.from_euler("z", float(angle) if s == ".L" else -float(angle))
        local[:, i] = (roll*Rotation.from_euler("xyz", local[:, i])).as_euler("xyz")
    return np.concatenate(out)


def retarget_cmu(source, rig, *, distribute=True):
    """Return frame rate, root displacement (m) and local extrinsic XYZ angles (rad)."""
    fps, p, r = source
    names = rig.skeleton.joint_names
    rest = dict(zip(names, rig.bind_matrices[:, :3, 3].detach().cpu().numpy().astype(float)))
    world = {}

    def bind(src, *dst, target=None, child=None):
        rotation = r[src][1:]@r[src][0].T
        if child:
            axis = p[child][0]-p[src][0]
            arm = rest[target]-rest[dst[0]]
            alignment = Rotation.align_vectors(axis, arm)[0].as_matrix()
            rotation = rotation@alignment
        for name in dst:
            world[name] = rotation

    bind("Hips", "root")
    bind("LowerBack", "spine05", "spine04")
    bind("Spine", "spine03", "spine02")
    bind("Spine1", "spine01")
    bind("Neck", "neck01")
    bind("Neck1", "neck02", "neck03")
    bind("Head", "head")
    scale = []
    for src, s in (("Left", ".L"), ("Right", ".R")):
        bind(src+"Shoulder", "clavicle"+s, "shoulder01"+s)
        bind(src+"Arm", "upperarm01"+s, "upperarm02"+s, target="lowerarm01"+s, child=src+"ForeArm")
        bind(src+"ForeArm", "lowerarm01"+s, "lowerarm02"+s, target="wrist"+s, child=src+"Hand")
        bind(src+"Hand", "wrist"+s, target="finger3-1"+s, child=src+"HandIndex1")
        bind(src+"UpLeg", "upperleg01"+s, "upperleg02"+s, target="lowerleg01"+s, child=src+"Leg")
        bind(src+"Leg", "lowerleg01"+s, "lowerleg02"+s, target="foot"+s, child=src+"Foot")
        bind(src+"Foot", "foot"+s, target="toe3-1"+s, child=src+"ToeBase")
        before = [p[src+k][0] for k in ("UpLeg", "Leg", "Foot")]
        after = [rest[k+s] for k in ("upperleg01", "lowerleg01", "foot")]
        scale.append(np.linalg.norm(np.diff(after, axis=0), axis=1).sum() /
                     np.linalg.norm(np.diff(before, axis=0), axis=1).sum())
    displacement = (p["Hips"][1:] - p["Hips"][1])*np.mean(scale)
    local = np.zeros((len(displacement), len(names), 3), dtype="f4")
    for i, (name, j) in enumerate(zip(names, rig.skeleton.parent_indices)):
        parent = world[names[j]] if j >= 0 else np.eye(3)
        if name not in world:
            world[name] = parent
            continue
        rotation = parent.swapaxes(-1, -2)@world[name]
        local[:, i] = Rotation.from_matrix(rotation).as_euler("xyz")
    if distribute:
        _distribute(local, rig, rest)
        _hands(local, names, rest, r)
    # Transfer stance and flight separately. Contact is measured from the low
    # percentile of each marker, so the ankle and toe can have different offsets.
    heights = np.stack([p[s+k][1:, 1] for s in ("Left", "Right") for k in ("Foot", "ToeBase")], 1)
    clearance = np.min(heights-np.percentile(heights, 5, axis=0), axis=1)*np.mean(scale)
    displacement[:, 1] = np.maximum(0., clearance-.012) - _contacts(rig, local, distribute)
    return fps, displacement.astype("f4"), local
