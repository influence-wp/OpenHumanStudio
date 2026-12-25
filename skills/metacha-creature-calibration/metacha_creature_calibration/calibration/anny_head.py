"""Calibrate a separate, weighted head binding for the registered ANny hm08 mesh."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .checks import fingerprint
from .geometry import crossings
from .identity import spatial_filter
from .views import SIZE, project, raster


def snapshot(path):
    return fingerprint(*[np.frombuffer((path / name).read_bytes(), dtype=np.uint8)
                         for name in ("head_binding.npz", "binding.png")])


def face_chain(bones, parents, weights):
    """Bypass unweighted construction pivots, retaining every weighted descendant."""
    if len(bones) != len(parents) or any(not -1 <= int(p) < i for i, p in enumerate(parents)):
        raise ValueError("Invalid head hierarchy")
    head = bones.index("head")
    chain = {head}
    for i, parent in enumerate(parents):
        if int(parent) in chain:
            chain.add(i)
    order = [head, bones.index("eye.L"), bones.index("eye.R"), bones.index("jaw")]
    order += [i for i in sorted(chain) if i not in order and weights[:, i].max() > 0.]
    result = [-1]
    for i in order[1:]:
        p = int(parents[i])
        while p >= 0 and p not in order:
            p = int(parents[p])
        if p < 0 or order.index(p) >= order.index(i):
            raise ValueError("Invalid head hierarchy")
        result.append(order.index(p))
    names = [bones[i] if k < 4 else "bd_"+bones[i] for k, i in enumerate(order)]
    return order, names, result


def views(path, base, faces, joints, skin, mouth):
    sheet = Image.new("RGB", (3*SIZE, 2*SIZE), "#121824")

    def panel(slot, direction, v, f, color, bone=False):
        camera = project(v[np.unique(f)], direction, "Y")
        q = camera(v)
        ids, _ = raster(q, f)
        a, b, c = v[f].transpose(1, 0, 2)
        n = np.cross(b-a, c-a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-12)
        light = .35 + .65*np.abs(n @ [-.41, .55, .72])
        rgb = np.clip((color[f].mean(1)*light[:, None])[ids], 0, 255).astype(np.uint8)
        rgb[ids < 0] = (18, 24, 36)
        image = Image.fromarray(rgb)
        if bone:
            draw = ImageDraw.Draw(image)
            xy = camera(joints)[:, :2]
            for i, (x, y) in enumerate(xy):
                draw.ellipse((x-3, y-3, x+3, y+3), fill="#ffe451" if i == 3 else "#38efe5")
        sheet.paste(image, (SIZE*(slot % 3), SIZE*(slot // 3)))

    color = np.tile([168., 183., 208.], (len(base), 1))
    color += skin[:, 3:4]*[86., -74., -179.]
    color += skin[:, 4:].sum(1, keepdims=True)*[81., -92., -63.]
    head = faces[(base[faces, 1] > joints[3, 1]-.1).all(1)]
    panel(0, (0, 0, 1), base, head, color, True)
    panel(1, (1, 0, 0), base, head, color, True)
    v, f, tags = mouth["vertices"], mouth["faces"].astype(int), mouth["tags"]
    tooth = np.where(tags[:, 2:3] < .5, [239., 227., 198.], [194., 99., 108.])
    upper = tags[f[:, 0], 0] < .5
    weight = mouth["weight"][:, None]
    panel(2, (0, 0, 1), v, f, (1-weight)*[88., 211., 238.] + weight*[248., 154., 73.])
    panel(3, (0, -1, 0), v, f[upper], tooth)
    panel(4, (0, 1, 0), v, f[~upper], tooth)
    parts = np.vstack([v, base])
    section = np.vstack([f, mouth["tongue"].astype(int)+len(v), mouth["cavity"].astype(int)+len(v)])
    panel(5, (1, 0, 0), parts, section[(parts[section, 0] <= .001).all(1)], np.vstack([tooth, color]))
    sheet.save(path)


def bind_head(source, directory):
    import anny
    import torch
    from .workflow import write_json
    with np.load(source, allow_pickle=False) as data:
        mouth = dict(data)
    with torch.no_grad():
        rig = anny.Anny(topology="anny-full", rig="makehuman", phenotypes="all")
        state = rig()
    ids, faces = np.unique(rig.faces.cpu().numpy(), return_inverse=True)
    faces = faces.reshape(-1, 3)
    topology = sha256(faces.astype("<u4").tobytes()).hexdigest()
    if topology != mouth["topology"].item():
        raise ValueError("Mismatched registered teeth and head topology")
    base, joints = [state[key][0].cpu().numpy()[:, [0, 2, 1]]*[1, 1, -1]
                    for key in ("rest_vertices", "rest_bone_heads")]
    ground = base[ids, 1].min()
    base[:, 1] -= ground
    joints[:, 1] -= ground
    reference = base[ids]
    if not np.allclose(reference[mouth["field_ids"]], mouth["field_rest"], rtol=0., atol=1.e-6):
        raise ValueError("Oral attachment and reference rest positions differ")
    weights = np.zeros((len(ids), len(rig.bone_labels)), dtype=np.float32)
    np.add.at(weights, (np.arange(len(ids))[:, None], rig.vertex_bone_indices.cpu().numpy()[ids]),
              rig.vertex_bone_weights.cpu().numpy()[ids])
    order, names, parents = face_chain(list(rig.bone_labels), rig.bone_parents, weights)
    skin = weights[:, order]
    skin /= np.maximum(skin.sum(1, keepdims=True), 1.e-12)
    jaw, _, gum, index = mouth["tags"].T
    crowns = np.stack([jaw[gum == 0], index[gum == 0]], 1)
    tongue = np.unique(mouth["tongue"])
    # Blend across the continuous palatal tissue only. Each crown stays rigid.
    mandible = jaw.copy()
    soft = gum > .5
    mandible[soft] = np.clip(spatial_filter(mouth["vertices"][soft], .003) @ jaw[soft], 0., 1.)
    teeth = np.column_stack([1-mandible, mandible])
    volume = np.vstack([mouth["vertices"], reference])
    f = mouth["faces"].astype(int)
    inner = np.vstack([mouth["tongue"], mouth["cavity"]]).astype(int)+len(mouth["vertices"])
    hits = crossings(volume, np.vstack([f, inner]))
    contacts = sum(min(i, j) < len(f) <= max(i, j) for i, j in hits)
    checks = dict(crowns=len(np.unique(crowns, axis=0)), contacts=contacts, tongue_vertices=len(tongue),
                  rigid=bool(np.isin(crowns[:, 0], [0., 1.]).all()),
                  tongue_skinned=bool((skin[tongue, :][:, [n.startswith("bd_tongue") for n in names]].sum(1) > 0).all()),
                  normalized=bool(np.all(teeth >= 0) and np.allclose(teeth.sum(1), 1.)
                                  and np.allclose(skin[skin.sum(1)>0].sum(1), 1.)))
    ok = checks["crowns"] == 32 and not contacts and all(checks[k] for k in ("rigid", "tongue_skinned", "normalized"))
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "head_binding.npz", topology=topology, mouth=fingerprint(mouth),
                        names=names, parents=parents, joints=joints[order].astype("<f4"), skin=skin,
                        reference=reference.astype("<f4"), retained=ids.astype("<u2"),
                        helpers=base[14992:15060].astype("<f4"), teeth=teeth)
    views(out / "binding.png", reference, faces, joints[order], skin, dict(mouth, weight=mandible))
    report = dict(format="metacha.head-binding/1", status="REVIEW" if ok else "FAIL", checks=checks,
                  joints=names, snapshot=snapshot(out))
    write_json(out / "report.json", report)
    print(report["status"], len(names), "joints", checks)
    return report
