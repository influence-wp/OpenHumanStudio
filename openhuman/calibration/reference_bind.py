"""Fit the local MetaHuman body reference to a neutral humanoid mesh."""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..core.specs import JointPlan, PatchSpec, SkeletonSpec
from ..rigger.aux_rig_transfer import AuxRigTemplate, AuxRigTransfer, _vertex_normals
from .autorig import diffuse


def _fit(t, v, faces, landmarks):
    # Landmarks resolve limb direction and reach. Joint locations come from
    # the posed reference and the displacement of its registered surface.
    pairs = {"pelvis": "pelvis"}
    for side in ("l", "r"):
        # Locate the shoulder below the deltoid crest using the reference
        # joint-to-skin depth. Keep the elbow near the target arm's bend.
        sign = 1 if side == "l" else -1
        shoulder = landmarks[side+"_shoulder"]
        src = t.world_joints[t.joint_names.index("upperarm_"+side)]
        shoulder[0] = .6*src[0]+.4*shoulder[0]
        def cap(vertices, x):
            strip = vertices[(abs(vertices[:, 0]-x)<.014) & (vertices[:, 1]>1.22)]
            return np.array([strip[:, 1].max(), .5*(strip[:, 2].min()+strip[:, 2].max())]) if len(strip) else None
        top = cap(v, shoulder[0])
        if top is not None:
            shoulder[1:] = top + src[1:]-cap(t.vertices, src[0])
        wrist = landmarks[side+"_wrist"]
        elbow = landmarks[side+"_elbow"]
        samples = []
        for x in np.linspace(shoulder[0], wrist[0], 27)[5:-3]:
            band = v[(abs(v[:, 0]-x)<.012) & (v[:, 1]>.78)]
            if len(band):
                samples.append(.5*(band.min(0)+band.max(0)))
        if len(samples) >= 12:
            # Two connected lines fitted to the cross-section centers.
            centers = np.array(samples)
            u = centers[:, 0]*sign
            def residual(i):
                design = np.column_stack([np.ones_like(u), u, np.maximum(u-u[i], 0)])
                predicted = design@np.linalg.lstsq(design, centers, rcond=None)[0]
                return np.linalg.norm(predicted-centers)
            i = min(range(4, len(u)-4), key=residual)
            if np.linalg.norm(centers[i]-elbow) < .075:
                elbow[:] = centers[i]
        for src, dst in (("upperarm", "shoulder"), ("lowerarm", "elbow"), ("hand", "wrist"),
                         ("thigh", "thigh"), ("calf", "knee"), ("foot", "ankle")):
            pairs[src+"_"+side] = side+"_"+dst
    posed, joints = AuxRigTransfer._align_pose_to_target(
        t, np.array(list(landmarks.values())), list(landmarks), pairs)
    ids = [t.joint_names.index(key) for key in pairs]
    targets = np.array([landmarks[key] for key in pairs.values()])
    # Correct length differences continuously, with central anchors to keep the
    # thorax and the head independent of wrist and ankle displacement.
    for name in ("head", "spine_04", "spine_05"):
        ids.append(t.joint_names.index(name))
        targets = np.vstack([targets, joints[ids[-1]]])
    anchors = joints[ids]
    d, idx = cKDTree(anchors).query(np.vstack([posed, joints]), k=len(ids))
    weights = 1/np.maximum(d, .025)**2
    weights /= weights.sum(1, keepdims=True)
    delta = np.einsum("ij,ijk->ik", weights, (targets-anchors)[idx]).astype(np.float32)
    posed += delta[:len(posed)]
    joints += delta[len(posed):]
    fitted, _, _ = AuxRigTransfer._conform_surface(posed, t.faces, v, faces, device="cpu")
    # Estimate internal landmarks from the nearby skin displacement, preserving
    # their depth below the surface. Snap only explicit surface anchors.
    dist, near = cKDTree(posed).query(joints, k=128)
    kernel = 1/np.maximum(dist, .015)**2
    kernel /= kernel.sum(1, keepdims=True)
    joints += np.einsum("ij,ijk->ik", kernel, (fitted-posed)[near])
    joints[0] = 0
    return fitted, joints


def _projection(src, src_faces, tgt, tgt_faces):
    d, idx = cKDTree(src).query(tgt, k=12)
    normals = _vertex_normals(src, src_faces)[idx]
    dot = np.einsum("vki,vi->vk", normals, _vertex_normals(tgt, tgt_faces))
    w = (.01+np.maximum(dot, 0)**2)/np.maximum(d, .001)**2
    w /= w.sum(1, keepdims=True)
    return csr_matrix((w.ravel(), (np.repeat(np.arange(len(tgt)), idx.shape[1]), idx.ravel())),
                      shape=(len(tgt), len(src)))


def _chest(v, names, parents, xyz, surface, w):
    # Four passive patches per side in addition to the source pectoral bones.
    # Locate them on the registered anterior chest, not at fixed world offsets.
    thorax = names.index("spine_05")
    front = np.flatnonzero(v[:, 2] > xyz[thorax][2])
    tree = cKDTree(v[front])
    for side, sign in (("l", 1), ("r", -1)):
        pec = names.index("bd_clavicle_pec_"+side)
        span = abs(xyz[names.index("upperarm_"+side)][0]-xyz[thorax][0])
        center = xyz[pec] + np.array([-.15*sign, -.19, 0])*span
        columns = []
        for part, dx, dy in (("body", 0, 0), ("outer", .22, 0), ("lower", 0, -.21), ("inner", -.22, 0)):
            goal = center + span*np.array([sign*dx, dy, 0])
            anchor = int(front[tree.query(goal)[1]])
            surface[len(names)] = anchor
            names.append("bd_breast_"+part+"_"+side)
            parents.append(thorax if part == "body" else names.index("bd_breast_body_"+side))
            xyz.append(v[anchor])
            d = np.linalg.norm(v-v[anchor], axis=1)
            columns.append(np.exp(-.5*(d/(.16*span))**2))
        fields = np.column_stack(columns)
        # Keep these influences on tissue already supported by the chest.
        share = fields/(1+fields.sum(1, keepdims=True))
        support = [pec, thorax, names.index("spine_04")]
        added = share*w[:, support].sum(1, keepdims=True)
        w[:, support] *= 1-share.sum(1, keepdims=True)
        w = np.column_stack([w, added])
    return w


def _peer(name):
    if name.endswith(("_l", "_r")):
        return name[:-1]+("l" if name.endswith("_r") else "r")
    return None


def bind_humanoid(arch, guesses, points, reference):
    if reference is None:
        reference = next((Path(__file__).resolve().parents[2]/"benchmarks/humanoit_home").rglob("form-v1.bin"), None)
    if not reference:
        raise ValueError("Provide a MetaHuman form-v1.bin with --reference or use visual annotations")
    t = AuxRigTemplate.from_metahuman_form_bin(reference)
    frame = np.eye(3, dtype=np.float32)
    if arch.up_axis == "Z":
        frame = frame[:, [0, 2, 1]]
        frame[:, 2] *= -1
    raw = arch.vertices@frame
    scale = np.ptp(raw[:, 1])/np.ptp(t.vertices[:, 1])
    origin = np.array([points[0, 0], raw[:, 1].min(), (points@frame)[0, 2]-t.world_joints[1, 2]*scale], np.float32)
    v = (raw-origin)/scale
    landmarks = dict(zip(guesses, (points@frame-origin)/scale))
    fitted, positions = _fit(t, v, arch.faces, landmarks)
    proj = _projection(fitted, t.faces, v, arch.faces)
    tree = cKDTree(v)
    off, ids, values = t.skin_weights_csr
    # Keep body joints, skinned twists, and explicit surface anchors. Digit
    # articulation requires a separate hand/foot registration.
    mass = np.bincount(ids, values, minlength=len(t.joint_names))
    twists = [j for j in t.dependencies if "twist" in t.joint_names[j] and mass[j] > 1e-5]
    keep = sorted(t.body_core + twists + t.aux_joint_indices)
    lookup = {j: k for k, j in enumerate(keep)}
    core = [lookup[j] for j in t.body_core]
    dep = [lookup[j] for j in twists]
    plan = JointPlan()
    names, parents, xyz, surface = [], [], [], {}
    for j in keep:
        name = t.joint_names[j] if j in t.body_core else "bd_"+t.joint_names[j]
        p = int(t.parent_indices[j])
        while p >= 0 and p not in lookup:
            p = int(t.parent_indices[p])
        pos = positions[j]
        if j in twists:
            (p, a), (end, b) = t.dependencies[j]
            pos = a*positions[p]+b*positions[end]
            plan.followers[name] = t.joint_names[end]
        elif j in t.surface_anchors:
            anchor = int(tree.query(fitted[t.surface_anchors[j]])[1])
            surface[len(names)] = anchor
            pos = v[anchor]
        names.append(name)
        parents.append(lookup.get(p, -1))
        xyz.append(pos)

    # Resolve source-only finger/toe influences to the retained hand/ball.
    columns = []
    for j in range(len(t.joint_names)):
        while j not in lookup:
            j = int(t.parent_indices[j])
        columns.append(lookup[j])
    source = csr_matrix((values, np.asarray(columns)[ids], off), shape=(len(t.vertices), len(keep)))
    projected = (proj@source).toarray()
    w = diffuse(v, arch.faces, projected, .021, 4)
    for j, name in enumerate(names):
        if _peer(name):
            sign = 1 if name.endswith("_l") else -1
            w[:, j] *= np.clip(.5+sign*v[:, 0]/.055, 0, 1)
    w = _chest(v, names, parents, xyz, surface, w)
    # Preserve rigid skull support in the reference. Smoothly release it
    # towards the neck, without diffusing shoulder weights into the lips.
    head = names.index("head")
    u = np.clip((w[:, head]-.80)/.17, 0, 1)
    rigid = u*u*(3-2*u)
    w *= 1-rigid[:, None]
    w[:, head] += rigid
    w[w < 1e-5] = 0
    np.put_along_axis(w, np.argpartition(-w, 8, axis=1)[:, 8:], 0, axis=1)
    arch.default_skin_weights = (w/w.sum(1, keepdims=True)).astype(np.float32)
    world = (np.asarray(xyz, np.float32)*scale+origin)@frame.T
    offsets = world.copy()
    offsets[1:] -= world[parents[1:]]
    arch.skeleton = SkeletonSpec(names, parents, offsets, np.zeros_like(offsets), core, surface, dep)
    arch.character_type = "humanoid"
    arch.symmetry_mode = "bilateral"
    arch.regions = []
    masks = np.column_stack(list(t.region_masks.values()))
    fields = diffuse(v, arch.faces, proj@masks, .005, 1)
    for name, field in zip(t.region_masks, fields.T):
        idx = np.flatnonzero(field)
        arch.regions.append(PatchSpec(name, idx, field[idx].astype(np.float32), _peer(name)))
    plan.mirrors = {n: _peer(n) for n in names if _peer(n) in names}
    for j in core[1:]:
        name = names[j]
        if name.endswith(("_l", "_r")):
            part = name[:-2]
            region = dict(clavicle="shoulders", upperarm="shoulders", lowerarm="bicep",
                          hand="forearm", thigh="pelvis", calf="thigh", foot="calf", ball="foot")[part]
            if region not in ("shoulders", "pelvis"):
                region += name[-2:]
                plan.limits[region] = 1
        else:
            region = dict(spine_04="spine_03", spine_05="spine_04", neck_01="shoulders",
                          neck_02="neck_01", head="neck_01").get(name, "pelvis")
        plan.owners[name] = region
    arch.joint_plan = plan
