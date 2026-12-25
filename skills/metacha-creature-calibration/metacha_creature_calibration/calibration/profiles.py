"""Anatomical annotations for the two known source topologies. No cross-species indices."""
import numpy as np

from ..core.specs import ArchetypeSpec, JointPlan, PatchSpec, RigSchema, SkeletonSpec
from ..datasets.base import FaceDataset, FaceSample
from .checks import rest_positions
from .identity import adjacency, spatial_filter


def _regions(fields):
    """Partition of unity, retaining small weights where they matter at seams."""
    weights = np.stack(list(fields.values()), axis=1)
    weights[weights < 1e-5] = 0
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-8)
    regions = []
    for name, w in zip(fields, weights.T):
        ids = np.flatnonzero(w).astype(np.int32)
        peer = name[:-2] + ("_r" if name.endswith("_l") else "_l")
        regions.append(PatchSpec(name, ids, w[ids].astype(np.float32),
                                 peer if name.endswith(("_l", "_r")) and peer in fields else None,
                                 int(w.argmax())))
    return regions


def _pair(names):
    mirrors = {}
    for name in names:
        if name.endswith((".L", "_l")):
            peer = name[:-2] + (".R" if name.endswith(".L") else "_r")
            if peer in names:
                mirrors[name], mirrors[peer] = peer, name
    return mirrors


def _anny(sk, v, w):
    """Structural translations belong to distal endpoints. A split shaft has one DOF."""
    names = sk.joint_names
    plan = JointPlan(mirrors=_pair(names))
    groups = {
        "head": ["head", "eye.L", "eye.R"], "neck": ["neck01", "neck02", "neck03"],
        "shoulders": [], "chest": ["spine01", "spine02"], "abdomen_waist": ["spine03", "spine04"],
        "pelvis": ["root", "spine05", "pelvis.L", "pelvis.R"],
    }
    plan.owners.update(spine04="pelvis", spine03="pelvis", spine02="pelvis",
                       spine01="abdomen_waist", neck01="shoulders", neck02="neck", neck03="neck", head="neck")
    plan.limits.update(pelvis=3, abdomen_waist=1, neck=1, shoulders=3)
    plan.followers["spine05"] = "spine04"
    for side in ("L", "R"):
        tag = "_" + side.lower()
        suffix = "." + side
        groups["shoulders"] += ["clavicle" + suffix, "shoulder01" + suffix]
        for n in ("clavicle", "shoulder01", "upperarm01"):
            plan.owners[n + suffix] = "shoulders"
        plan.owners["upperleg01" + suffix] = "pelvis"
        plan.fixed.append("eye" + suffix)
        plan.followers["pelvis" + suffix] = "upperleg01" + suffix
        for name, bone, end in (("upperarm", "upperarm", "lowerarm01"), ("forearm", "lowerarm", "wrist"),
                                ("thigh", "upperleg", "lowerleg01"), ("calf", "lowerleg", "foot")):
            helper = bone + "02" + suffix
            groups[name + tag] = [bone + "01" + suffix, helper]
            plan.owners[end + suffix] = name + tag
            plan.followers[helper] = end + suffix
            plan.carriers[end + suffix] = helper
            plan.limits[name + tag] = 1
        for name, prefixes in (("hand", ("finger", "metacarpal")), ("foot", ("toe",))):
            ends = [n for n in names if n.endswith(suffix) and n.startswith(prefixes)]
            groups[name + tag] = [("wrist" if name == "hand" else "foot") + suffix] + ends
            plan.owners.update({n: name + tag for n in ends})
            plan.limits[name + tag] = 11 if name == "hand" else 6
    fields = {k: w[:, [names.index(n) for n in g]].sum(1) for k, g in groups.items()}
    joints = dict(zip(names, rest_positions(sk)))
    mid = joints["spine01"][2] + .035
    front = np.clip((v[:, 2] - mid) / .12 + .5, 0, 1)
    fields["back"] = fields["chest"] * (1 - front)
    fields["chest"] *= front

    # Separate the joint neighbourhood without adding a second length control.
    for side in ("L", "R"):
        tag = "_" + side.lower()
        for label, src, dst, proximal, hinge, width in (
            ("elbow", "upperarm", "forearm", "upperarm01", "lowerarm01", .17),
            ("wrist", "forearm", "hand", "lowerarm01", "wrist", .14),
            ("knee", "thigh", "calf", "upperleg01", "lowerleg01", .15),
        ):
            pivot = joints[hinge + "." + side]
            axis = pivot - joints[proximal + "." + side]
            t = (v-pivot) @ axis / (axis @ axis)
            blend = np.exp(-.5*(t/width)**2)
            fields[label + tag] = (fields[src + tag] + fields[dst + tag]) * blend
            fields[src + tag] *= 1-blend
            fields[dst + tag] *= 1-blend

    # The pelvic, posterior and medial masks share the same proximal support.
    scale = abs(joints["upperleg01.L"][0] - joints["upperleg01.R"][0])
    x, y, z = ((v-joints["root"])/scale).T
    rear = np.clip(-z/.38, 0, 1) * np.exp(-.5*(y/.37)**2)
    inner = np.clip((z+.12)/.45, 0, 1) * np.exp(-.5*((x/.21)**2 + ((y+.20)/.27)**2))
    support = ("pelvis", "thigh_l", "thigh_r")
    pool = sum(fields[k] for k in support)
    fields["gluteus"], fields["groin"] = pool * rear, pool * inner
    for key in support:
        fields[key] *= 1-rear-inner
    return fields, plan


def anny_body_pca(arch):
    """Anatomical capacities of the 27 matched body patches, in ANny's own naming."""
    sizes = dict(head=1, neck=12, back=12, gluteus=12, groin=12)
    return dict(global_modes=15, shape_limits={r.name: sizes.get(r.name, 15) for r in arch.regions})


def _smal(sk, v, w):
    # In SMAL, the front limbs emerge from the withers, the tail from the pelvis.
    plan = JointPlan(mirrors=_pair(sk.joint_names))
    groups = dict(pelvis=[0, 1, 2], abdomen=[3, 4], chest=[5, 6], neck=[15], head=[16, 32], tail=list(range(25, 32)))
    plan.followers["spine_base"] = "lumbar"
    plan.owners.update(lumbar="pelvis", belly="abdomen", spine="abdomen", chest="chest",
                       withers="chest", neck="neck", head="neck")
    for t in range(25, 32):
        plan.owners[sk.joint_names[t]] = "tail"
    for side, off in (("l", 0), ("r", 4)):
        for start, owner, parts in ((7, "chest", ("fore_upper", "fore_lower", "fore_pastern", "front_paw")),
                                    (17, "pelvis", ("hind_upper", "hind_lower", "hind_pastern", "hind_paw"))):
            for k, name in enumerate(parts):
                j = start + k + off
                region = name + "_" + side
                groups[region] = [j]
                plan.owners[sk.joint_names[j]] = owner
                owner = region
    return {k: w[:, g].sum(1) for k, g in groups.items()}, plan


def calibrate_ranks(dataset):
    """Estimate unspecified core translation ranks from training identities alone."""
    arch = dataset.archetype
    sk, plan = arch.skeleton, arch.joint_plan
    points = dataset.world_joints_array().astype(float)
    for region in sorted(set(plan.owners.values()) - plan.limits.keys()):
        ends = [n for n in sk.joint_names if plan.owners.get(n) == region]
        ids = [sk.joint_names.index(n) for n in ends]
        parents = [sk.parent_indices[sk.joint_names.index(plan.carriers.get(n, n))] for n in ends]
        # Fixed orthogonal changes of parent frames preserve the singular values.
        x = (points[:, ids] - points[:, parents]).reshape(len(points), -1)
        energy = np.linalg.svd(x - x.mean(0), compute_uv=False)**2
        plan.limits[region] = 1 + int(np.searchsorted(np.cumsum(energy), .9995 * energy.sum()))


def body_regions(arch):
    animal = arch.character_type == "creature"
    sk = arch.skeleton
    fields, plan = (_smal if animal else _anny)(sk, arch.vertices, arch.default_skin_weights)
    mirror = arch.symmetry_vertex_map
    # Use both sides to avoid preserving small asymmetries in the original skin maps.
    op = spatial_filter(arch.vertices, .041 if animal else .019)
    masks = {}
    for name, w in fields.items():
        other = name
        if name.endswith(("_l", "_r")):
            other = name[:-2] + ("_r" if name.endswith("_l") else "_l")
        masks[name] = op @ (.5 * (w + fields[other][mirror]))
    arch.regions = _regions(masks)
    sk.dependent_joint_indices = [i for i, n in enumerate(sk.joint_names) if n in plan.followers]
    sk.core_joint_indices = [i for i, n in enumerate(sk.joint_names)
                             if n not in plan.followers and i not in sk.surface_joint_vertex_map]
    arch.joint_plan = plan
    arch.staged_solver = True
    arch.rig_schema = None
    arch.name = "metacha_smal" if animal else "metacha_anny"
    arch.skeleton_proportions = []


# Centres and falloffs in each source template's own head frame, in metres.
# Signed X anchors are mirrored only for these bilateral reference meshes.
_ANNY_HEAD = {
    "forehead": ((0, .094, .080), (.063, .040, .054)),
    "brow": ((.032, .062, .094), (.025, .010, .022)),
    "eye": ((.030, .040, .086), (.025, .016, .025)),
    "nose_bridge": ((0, .031, .103), (.013, .021, .025)),
    "nose_tip": ((0, .003, .110), (.020, .014, .026)),
    "cheek": ((.043, .007, .076), (.029, .034, .039)),
    "ear": ((.078, .018, -.007), (.019, .037, .027)),
    "mouth_upper": ((0, -.015, .105), (.030, .012, .021)),
    "mouth_lower": ((0, -.027, .103), (.030, .011, .022)),
    "jaw_chin": ((0, -.049, .071), (.057, .025, .054)),
}
_SMAL_HEAD = {
    "forehead": ((0, .126, .120), (.116, .081, .109)),
    "brow": ((.081, .092, .175), (.049, .032, .060)),
    "eye": ((.086, .058, .184), (.040, .034, .045)),
    "nose_bridge": ((0, .039, .234), (.052, .064, .069)),
    "nose_tip": ((0, -.032, .322), (.066, .040, .043)),
    "cheek": ((.101, -.007, .113), (.059, .085, .081)),
    "ear": ((.143, .149, .047), (.056, .086, .047)),
    "muzzle": ((0, -.063, .251), (.105, .062, .069)),
    "jaw_chin": ((0, -.143, .191), (.083, .052, .087)),
}


def _features(vertices, animal):
    fields, anchors = {}, {}
    for key, (center, radii) in (_SMAL_HEAD if animal else _ANNY_HEAD).items():
        for sign in ([1, -1] if center[0] else [1]):
            name = key + (("_l" if sign == 1 else "_r") if center[0] else "")
            c = np.array(center) * [sign, 1, 1]
            delta = (vertices - c) / radii
            fields[name] = np.exp(-np.einsum("ij,ij->i", delta, delta))
            anchors[name] = int(np.argmax(fields[name]))
    fields["cranium"] = .08 + .92 * np.clip(1. - sum(fields.values()), 0, 1)**2
    # Ear tips can be higher than the top of the skull.
    anchors["cranium"] = int((vertices[:, 1] - np.abs(vertices[:, 0])).argmax())
    jaw = [0, -.166, .255] if animal else [0, -.05, .102]
    anchors["jaw_chin"] = int(np.linalg.norm(vertices - jaw, axis=1).argmin())
    op = spatial_filter(vertices, .019 if animal else .005)
    fields = {key: op @ weight for key, weight in fields.items()}
    regions = _regions(fields)
    for r in regions:
        r.gizmo_vertex_index = anchors[r.name]
    return regions, anchors


def head_dataset(body):
    """Crop by skin support. Keep an exact index map and a zero-displacement cut boundary."""
    a = body.archetype
    sk = a.skeleton
    animal = a.character_type == "creature"
    names = ["head", "jaw"] if animal else ["head", "eye.L", "eye.R"]
    joints = [sk.joint_names.index(n) for n in names]
    sw = a.default_skin_weights[:, joints].copy()
    support = sw.sum(1)
    walk = adjacency(a.faces, a.num_vertices)
    mask = support > .04
    mask |= (walk @ mask) > 0
    mirror = a.symmetry_vertex_map
    mask |= mask[mirror]
    f = a.faces[mask[a.faces].all(1)]
    ids, inv = np.unique(f.ravel(), return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    local = np.full(len(mask), -1, dtype=np.int32)
    local[ids] = np.arange(len(ids))
    sym = local[mirror[ids]]
    cut = np.flatnonzero((walk @ (~mask))[ids] > 0)
    fade = spatial_filter(a.vertices, .025 if animal else .012) @ support
    fade = np.clip((fade[ids] - .06) / .86, 0, 1)
    fade = .5 * (fade + fade[sym])
    fade = fade * fade * (3 - 2 * fade)
    fade[cut] = 0
    # Weights of the omitted ancestors belong to the head root in the cropped view.
    sw[:, 0] += 1 - support
    j = rest_positions(sk)[joints]
    v = a.vertices[ids] - j[0]
    t = j - j[0]
    anchors_on_crop = {i: int(local[sk.surface_joint_vertex_map[j]]) for i, j in enumerate(joints)
                       if j in sk.surface_joint_vertex_map}
    root = SkeletonSpec(names, [-1] + [0] * (len(names) - 1), t, np.zeros_like(t),
                        [i for i in range(len(t)) if i not in anchors_on_crop],
                        surface_joint_vertex_map=anchors_on_crop)
    regions, anchors = _features(v, animal)
    for key, index in a.landmarks.items():
        if animal and local[index] >= 0:
            anchors[key] = int(local[index])
    arch = ArchetypeSpec(a.name + "_head", "face", "Y", v, faces,
                         skeleton=root, default_skin_weights=sw[ids], rig_schema=RigSchema(),
                         regions=regions, landmarks=anchors, symmetry_vertex_map=sym,
                         neck_seam_vertices=cut.tolist(), character_type=a.character_type,
                         body_vertex_indices=ids.astype(np.int32), attachment_weights=fade.astype(np.float32))
    samples = []
    for row in body.samples:
        points = row.world_joints[joints]
        samples.append(FaceSample(row.sample_id, row.neutral_vertices[ids] - points[0], points - points[0]))
    return FaceDataset(arch, samples)
