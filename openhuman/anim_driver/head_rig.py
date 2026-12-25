"""Bind a calibrated head and oral surface to an edited identity, then evaluate OpenRigLogic."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..calibration.checks import fingerprint
from ..calibration.identity import eye_components
from ..core.rig_logic import OpenRigLogic
from ..core.specs import GuiToRawRule, PSDRule, RigSchema, SkeletonSpec
from ..core.teeth import bite_clearance, mouth_transform, oral_asset, registered_mouth
from .facial_transfer import _blink_anny


def _guide_excursion(rig, rows, selected, opened):
    """Guide a translating mandible over the actual opposing cusps in the edited rest frame."""
    asset = oral_asset()
    tags = asset["tags"]
    lower = (tags[:, 0] > .5) & (tags[:, 2] < .5)
    upper = (tags[:, 0] < .5) & (tags[:, 2] < .5)
    teeth = rig.neutral_vertices[-len(tags):].detach().cpu().numpy().astype(float)
    jaw = rig.skeleton.joint_names.index("jaw")
    pivot = rig.bind_matrices[jaw, :3, 3].detach().cpu().numpy()
    start = jaw*rig.schema.dof_per_joint
    columns = rig.joint_matrix[start:start+6, :rows.shape[1]].detach().cpu().numpy().T
    motion = columns[opened]
    radius = teeth[lower]-pivot
    floor = teeth[upper, 1].min()
    posed = teeth.copy()
    for k in selected:
        change = rows[k]@columns
        for _ in range(3):
            arc = Rotation.from_euler("xyz", change[3:]).apply(radius)
            posed[lower] = arc+pivot+change[:3]
            tips = posed[lower, 1] > floor
            if not tips.any():
                break
            overlap = bite_clearance(posed, asset["faces"], tags)
            if not overlap:
                break
            # dY/da = T_y - theta*Z on the calibrated X hinge. Recheck after
            # each increment because rotation also changes the projected contact.
            descent = motion[3]*arc[tips, 2].min()-motion[1]
            step = min((overlap+1.e-5)/descent, 1.-rows[k, opened])
            rows[k, opened] += step
            change += step*motion


def facial_inputs(rig, values):
    """Capture convention. Leave space for lateral excursion and tongue extension."""
    names = rig.schema.gui_control_names
    x = np.asarray(values, dtype=np.float32).copy()
    if x.ndim not in (1, 2) or x.shape[-1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Invalid input curves")
    i = names.index
    lateral = x[..., i("jawLeft")]-x[..., i("jawRight")]
    excursion = np.hypot(lateral, x[..., i("jawForward")])
    opened = i("jawOpen")
    x[..., opened] = np.maximum(x[..., opened], np.maximum(.06*excursion, .8*x[..., i("tongueOut")]))
    selected = np.flatnonzero(excursion > 0)
    if len(selected):
        _guide_excursion(rig, x.reshape(-1, len(names)), selected, opened)
    # Recorded closure has its own amplitude. Express the available travel
    # as a fraction of aperture for the jawOpen × mouthClose product.
    x[..., i("mouthClose")] = np.minimum(1., x[..., i("mouthClose")]/np.maximum(x[..., i("jawOpen")], 1.e-6))
    return x


def _assemble(arch, body, teeth, data):
    v = body["vertices"]
    frame = mouth_transform(v)
    scale, origin = np.asarray(frame["scale"]), np.asarray(frame["origin"])
    names = list(arch.skeleton.joint_names)
    parents = list(arch.skeleton.parent_indices)
    links = [names.index(k) for k in data["names"][:3]]
    for k, p in zip(data["names"][3:], data["parents"][3:]):
        parents.append(links[p])
        links.append(len(names))
        names.append(str(k))
    joints = data["joints"]*scale+origin
    correction = v-(data["reference"]*scale+origin)
    w = data["skin"][:, 4:]
    joints[4:] += (w.T@correction)/w.sum(0)[:, None]
    world = np.vstack([body["world_joints"], joints[3:]]).astype("f4")
    local = world.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            local[j] -= world[p]
    skeleton = SkeletonSpec(names, parents, local, np.zeros_like(local))
    merged = np.vstack([v, teeth]).astype("f4")
    faces = np.vstack([arch.faces, oral_asset()["faces"].astype(int)+len(v)])
    skin = np.zeros((len(merged), len(names)), np.float32)
    skin[:len(v), :arch.skeleton.num_joints] = arch.default_skin_weights
    # Preserve every non-head influence at the seam and distribute only the head mass.
    ids = np.flatnonzero(data["skin"].sum(1) > 0)
    mass = skin[np.ix_(ids, links[:3])].sum(1)
    skin[np.ix_(ids, links)] = mass[:, None]*data["skin"][ids]
    eye_ids = np.unique(arch.faces[eye_components(arch) > 0])
    side = np.argmax(skin[np.ix_(eye_ids, links[1:3])], axis=1)
    skin[eye_ids] = 0.
    skin[eye_ids, np.asarray(links[1:3])[side]] = 1.
    skin[len(v):, [links[0], links[3]]] = data["teeth"]
    return skeleton, merged, faces, skin, np.asarray(links), world, scale, eye_ids


def bind_performance(arch, body, teeth, source):
    """One skinning pass for the body, the eyes, the tongue and both dental arches."""
    with np.load(source, allow_pickle=False) as f:
        data = dict(f)
    if (not registered_mouth(arch) or data["mouth"].item() != fingerprint(oral_asset())
            or len(teeth) != len(data["teeth"])):
        raise ValueError("Facial rig and neutral asset do not match")
    sk, v, faces, skin, links, world, scale, eye_ids = _assemble(arch, body, teeth, data)
    names = data["controls"].tolist()
    n, raw = len(body["vertices"]), len(names)
    opened, closed, tongue = (names.index(k) for k in ("jawOpen", "mouthClose", "tongueOut"))
    products = [PSDRule("lipSeal", 0, [opened, closed], [1., 1.]),
                PSDRule("tongueArc", 1, [tongue, tongue], [1., 1.])]
    schema = RigSchema(names, names, [GuiToRawRule(i, i, 0., 1., 1., 0.) for i in range(raw)], products)
    inputs = [[i] for i in range(raw)]+[p.input_control_indices for p in products]
    count = len(inputs)
    joint = np.zeros((count, sk.num_joints, 6), dtype="f4")
    joint[:raw, links[1:4]] = data["motion"]
    joint[:raw, links[1:4], :3] *= scale
    jaw = links[3]
    lower = [jaw]
    for i in links[4:]:
        if sk.parent_indices[i] in lower:
            lower.append(i)
    jaw_mass = skin[:n, lower].sum(1)
    delta = np.empty((count, n, 3))
    delta[:raw] = data["residual"]*scale
    delta[raw] = delta[closed]
    delta[closed] = 0.
    # The tongue lifts over the incisor before extending: t(1-t) is zero at both endpoints.
    delta[tongue] += data["tip"]*scale
    delta[raw+1] = -data["tip"]*scale
    left = np.array([13333, 13345, 13320, 13338])
    lids = [(names.index("eyeBlinkLeft"), left), (names.index("eyeBlinkRight"), arch.symmetry_vertex_map[left])]
    for i, ids in lids:
        blink = v[:n].copy()
        _blink_anny(blink, arch, ids, .972, head=links[0])
        delta[i] = blink-v[:n]
    # Subtract the motion already delivered by jaw skinning from every target.
    for i in np.flatnonzero(np.any(joint[:count, jaw], axis=1)):
        t = joint[i, jaw]
        rigid = Rotation.from_euler("xyz", t[3:]).apply(v[:n]-world[jaw])+t[:3]+world[jaw]-v[:n]
        delta[i] += (data["hinge"]-jaw_mass)[:, None]*rigid
        if i == opened:
            delta[raw] -= (data["seal"]*data["hinge"])[:, None]*rigid
    delta[:, eye_ids] = 0.

    # Fit auxiliary world translations to the remaining signal, then factor them
    # into local parent-relative translations. The teeth receive no blend shapes.
    aux = links[4:]
    A = skin[:n, aux].astype(float)
    solve = np.linalg.solve(A.T@A+.05*np.eye(len(aux)), A.T)
    shift = (solve @ delta.transpose(1, 0, 2).reshape(n, -1)).reshape(len(aux), count, 3)
    joint[:count, aux, :3] = shift.transpose(1, 0, 2)
    residual = delta - (A@shift.reshape(len(aux), -1)).reshape(n, count, 3).transpose(1, 0, 2)
    for i in reversed(aux):
        parent = sk.parent_indices[i]
        if parent in aux:
            joint[:count, i, :3] -= joint[:count, parent, :3]
    # The displacement of a mandibular influence rotates with its parent. Fit
    # the pre-skin coordinates at closed, half and full aperture. Products of
    # raw controls carry the mixed terms through the existing RigLogic PSD stage.
    moving = np.isin(aux, lower)
    under = (A[:, moving]@shift[moving].reshape(moving.sum(), -1)).reshape(n, count, 3).transpose(1, 0, 2)
    t = joint[opened, jaw].astype(float)
    radius = v[:n]-world[jaw]

    def inverse_shapes(amount):
        r = Rotation.from_euler("xyz", t[3:]*amount).as_matrix()-np.eye(3)
        inv = np.linalg.inv(np.eye(3)+jaw_mass[:, None, None]*r)
        target = residual - under@r.T
        # The rigid arc at the intermediate pose differs from the chord.
        arc = radius@r.T/amount + t[:3]
        target[opened] += (data["hinge"]-jaw_mass)[:, None]*arc + data["residual"][opened]*scale-delta[opened]
        target[raw] += data["residual"][closed]*scale - delta[raw] - (data["seal"]*data["hinge"])[:, None]*arc
        return np.einsum("vij,cvj->cvi", inv, target)

    start, mid, end = (inverse_shapes(amount) for amount in (1.e-6, .5, 1.))
    quadratic = 2*(end + start - 2*mid)
    linear = end-start-quadratic
    shapes = list(start)

    def product(controls, correction):
        if np.max(np.abs(correction)) < .00004:
            return
        key = "*".join(names[k] for k in controls)
        schema.psd_rules.append(PSDRule(key, len(schema.psd_rules), controls, [1.]*len(controls)))
        shapes.append(correction)

    for i, factors in enumerate(inputs):
        product(factors+[opened], linear[i])
        product(factors+[opened, opened], quadratic[i])
    # Measure how lid closure changes after squint and cheek movements.
    for blink, ids in lids:
        for i in range(raw):
            if i == blink:
                continue
            start = v[:n]+delta[i]
            end = start.copy()
            _blink_anny(end, arch, ids, .972, head=links[0])
            product([blink, i], end-start-delta[blink])

    columns = len(shapes)
    joint = np.pad(joint, ((0, columns-len(joint)), (0, 0), (0, 0)))
    offsets = np.zeros((columns, len(v), 3), dtype="f4")
    offsets[:, :n] = shapes
    return OpenRigLogic(v, faces, sk, skin, schema, joint.reshape(columns, -1).T, offsets.reshape(columns, -1).T)
