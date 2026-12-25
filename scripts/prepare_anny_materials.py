"""Import the CC0 MakeHuman system assets onto the matching ANny surface, offline."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree


def source():
    import anny
    import torch
    from anny.face_segmentation import get_face_segmentation_mask
    with torch.no_grad():
        m = anny.Anny(topology="anny-full", rig="anny", phenotypes="all")
        v = m()["rest_vertices"][0].numpy()[:, [0, 2, 1]].copy()
    v[:, 2] *= -1
    original, faces = np.unique(m.faces.cpu().numpy(), return_inverse=True)
    faces = faces.reshape(-1, 3)
    v[:, 1] -= v[original, 1].min()
    uv = m.texture_coordinates.cpu().numpy()[m.face_texture_coordinate_indices.cpu().numpy()]
    cavity = faces[get_face_segmentation_mask(m, ["mouth_cavity"]).cpu().numpy()]
    tongue = faces[get_face_segmentation_mask(m, ["tongue"]).cpu().numpy()]
    return v, original, faces, uv, cavity, tongue


def read_cage(path):
    uv, quads, tex = [], [], []
    for line in path.with_suffix(".obj").read_text(encoding="utf-8").splitlines():
        if line.startswith("vt "):
            uv.append([float(k) for k in line.split()[1:3]])
        elif line.startswith("f "):
            f, t = zip(*[(int(s[0])-1, int(s[1])-1) for s in (k.split("/") for k in line.split()[1:])])
            quads.append(f)
            tex.append(t)
    binding = path.with_suffix(".mhclo").read_text(encoding="utf-8")
    if "basemesh hm08" not in binding:
        raise ValueError(f"Expected a MakeHuman hm08 binding at {path}")
    rows = binding.split("verts 0\n", 1)[1].strip().splitlines()
    return np.array(quads), np.array(uv), np.array(tex), rows


def refine(x, quads, uv=False):
    """One Catmull-Clark level on a quad cage. Texture coordinates stay linear per face."""
    faces = x[quads].mean(1)
    edges = np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2)
    edges, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mid = x[edges].mean(1)
    new = x.copy()
    if not uv:
        boundary = counts == 1
        n = np.bincount(quads.ravel(), minlength=len(x))
        avg = np.zeros_like(x)
        np.add.at(avg, quads.ravel(), np.repeat(faces, 4, axis=0))
        np.add.at(avg, edges.ravel(), np.repeat(2*mid, 2, axis=0))
        active = n > 0
        valence = n[active, None]
        new[active] += (avg[active]/valence - 3*x[active])/valence
        b = edges[boundary]
        new[b] = x[b]
        np.add.at(new, b.ravel(), ((x[b[:, ::-1]]-x[b])*.125).reshape(-1, x.shape[1]))
        weighted = np.zeros_like(mid)
        np.add.at(weighted, inverse, np.repeat(faces, 4, axis=0))
        mid[~boundary] = .5*mid[~boundary] + .25*weighted[~boundary]
    edge_ids = inverse.reshape(quads.shape) + len(x)
    center_ids = np.arange(len(faces))[:, None] + len(x) + len(mid)
    out = np.stack([quads, edge_ids, np.broadcast_to(center_ids, quads.shape), np.roll(edge_ids, 1, 1)], 2)
    return np.vstack([new, mid, faces]), out.reshape(-1, 4)


def triangles(quads):
    return quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def fit_anny(p, jaw, tooth):
    """Rest registration of teeth_base on ANny, in metres. No runtime PCA coefficients."""
    upper = jaw < .5
    p[:, 1] += (.5-jaw) * .0018
    # Close contacts between the crowns in this particular library asset.
    for arch in (upper, ~upper):
        for i in range(16):
            mask = arch & (tooth == i)
            center = p[mask].mean(0)
            width = .85 if arch is upper and 2.5 <= abs(i-7.5) <= 5.5 else .935
            p[mask] = (p[mask]-center)*[width, 1, width] + center

    # Flare the posterior arch around the native tongue. Relieve the soft palate
    # and anterior vestibule, leaving the occlusal surfaces and lip border free.
    def ramp(t):
        return np.clip(t, 0, 1)
    x, y, z = p.T
    x *= 1.012 + .16*ramp((.133-z)/.024) + .10*ramp((.094-z)/.013)
    z += .00205*ramp((z-.09)/.032)*ramp((.031-abs(x))/.017)
    y += .011*ramp((.097-z)/.013)**2*upper
    y -= .001*ramp((z-.084)/.012)*ramp((.136-z)/.016)*(~upper)
    y += .0055*ramp((.09-z)/.017)*(~upper)
    z -= .0026*ramp((y-1.457)/.006)*ramp((z-.122)/.017)
    z += .00165*ramp((1.452-y)/.006)*ramp((z-.097)/.025)*ramp((.028-abs(x))/.009)*ramp((y-1.436)/.006)


def dental(assets, base):
    # .mhclo uses the full helper indices, not the compacted training vertex IDs.
    quad, uv, tex, rows = read_cage(assets / "teeth/teeth_base/teeth_base")
    reg = np.array([list(map(float, line.split())) for line in rows])
    ids = reg[:, :3].astype(int)
    if not (14992 <= ids.min() and ids.max() < 15128 and len(quad) == 3560 and len(reg) == 3868):
        raise ValueError("Expected teeth_base and the original upper/lower tooth helpers")
    axes = [(15077, 15111, .5002), (14993, 15061, .3132), (15061, 15068, .4465)]
    scale = [abs(base[i, k]-base[j, k])/length for k, (i, j, length) in enumerate(axes)]
    w = reg[:, 3:6]
    w /= w.sum(1, keepdims=True)
    pos = np.einsum("ij,ijk->ik", w, base[ids]) + reg[:, 6:]*scale
    jaw = np.clip(((ids < 15060)*w).sum(1), 0, 1)
    x, quads = refine(np.column_stack([pos, jaw]), quad)
    pos, jaw = x[:, :3].copy(), np.clip(x[:, 3], 0, 1)
    uv, tex = refine(uv, tex, uv=True)
    faces = triangles(quads)
    graph = coo_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, 1).ravel())))
    n, parts = csgraph.connected_components(graph, directed=False)
    gum = np.argmax(np.bincount(parts))
    tooth = np.full(len(x), -1, int)
    depth = np.zeros(len(x))
    for lower in (False, True):
        components = [i for i in range(n) if i != gum and (jaw[parts == i].mean() > .5) == lower]
        if len(components) != 16:
            raise ValueError("Expected 16 separate teeth on each arch")
        def order(i):
            cx, _, cz = pos[parts == i].mean(0)
            return np.sign(cx)*(.15-cz)
        for index, i in enumerate(sorted(components, key=order)):
            mask = parts == i
            tooth[mask] = index
            h = pos[mask, 1] * (1 if lower else -1)
            depth[mask] = (h-h.min())/np.ptp(h)
    fit_anny(pos, jaw, tooth)
    # Seat the embedded cervical ends inside the gum even at maximum crown length.
    for lower in (False, True):
        for index in range(16):
            mask = (jaw == lower) & (tooth == index)
            center = pos[mask & (depth < .26)].mean(0)
            falloff = np.clip((.33-depth[mask])/.28, 0, 1)
            pos[mask] -= (pos[mask]-center)*[.28, 0., .28]*falloff[:, None]
    tags = np.column_stack([jaw, depth, tooth == -1, tooth])
    return dict(vertices=pos.astype("<f4"), faces=faces.astype("<u2"),
                tags=tags.astype("<f4"), uv=uv[triangles(tex)].astype("<f4"))


def lashes(assets, base, retained):
    quads, uv, tex, lines = read_cage(assets / "eyelashes/eyelashes01/eyelashes01")
    x = base[np.array([int(line) for line in lines])]
    # Bind the lash cards to the outer skin, excluding ocular spheres and tongue.
    distance, idx = cKDTree(base[retained[retained < 13380]]).query(x, k=4)
    weights = 1/(distance+.0001)**3
    weights /= weights.sum(1, keepdims=True)
    offset = x - np.einsum("ij,ijk->ik", weights, base[retained[idx]])
    return dict(lash_ids=idx.astype("<u2"), lash_w=weights.astype("<f4"), lash_offset=offset.astype("<f4"),
                lash_faces=triangles(quads).astype("<u2"), lash_uv=uv[triangles(tex)].astype("<f4"))


def hair(assets, base, retained, name):
    path = assets / "hair" / name / name
    quads, uv, tex, _ = read_cage(path)
    lines = path.with_suffix(".mhclo").read_text(encoding="utf-8").splitlines()
    rows = np.array([list(map(float, line.split())) for line in lines
                     if len(line.split()) == 9 and line.split()[0].isdigit()])
    scale = np.zeros(3)
    for line in lines:
        if line.startswith(("x_scale ", "y_scale ", "z_scale ")):
            axis, i, j, size = line.split()
            k = "xyz".index(axis[0])
            scale[k] = abs(base[int(i), k]-base[int(j), k])/float(size)
    ids = rows[:, :3].astype(int)
    compact = np.searchsorted(retained, ids)
    if not np.array_equal(retained[compact], ids):
        raise ValueError(f"{name} needs unregistered helper vertices")
    w = rows[:, 3:6]
    w /= w.sum(1, keepdims=True)
    return {name+"_ids": compact.astype("<u2"), name+"_w": w.astype("<f4"),
            name+"_offset": (rows[:, 6:]*scale).astype("<f4"), name+"_faces": triangles(quads).astype("<u2"),
            name+"_uv": uv[triangles(tex)].astype("<f4")}


def prepare(assets, dest):
    from anny.paths import get_anny_root_dir
    base, retained, faces, uv, cavity, tongue = source()
    fingerprint = sha256(faces.astype("<u4").tobytes()).hexdigest()
    anchors = np.unique(cavity)
    mouth = dental(assets, base)
    field_ids = np.unique(np.concatenate((anchors, tongue.ravel())))
    core = dest / "core/assets"
    core.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(core / "hm08-mouth.npz", **mouth, topology=fingerprint,
                        anchor_ids=anchors.astype("<u2"), reference=base[retained[anchors]].astype("<f4"),
                        cavity=cavity.astype("<u2"), tongue=tongue.astype("<u2"),
                        field_ids=field_ids.astype("<u2"), field_rest=base[retained[field_ids]].astype("<f4"))
    studio = dest / "studio_app"
    materials = studio / "static/materials"
    materials.mkdir(parents=True, exist_ok=True)
    cards = lashes(assets, base, retained)
    for name in ("short02", "bob02"):
        cards.update(hair(assets, base, retained, name))
        shutil.copyfile(assets / f"hair/{name}/{name}_diffuse.png", materials / (name+".png"))
    shutil.copyfile(assets / "hair/short02/short02_normal.png", materials / "short02_normal.png")
    np.savez_compressed(studio / "hm08-surface.npz", topology=fingerprint, uv=uv.astype("<f4"), **cards)
    masks = get_anny_root_dir() / "data/mpfb2/textures"
    for name in ("sss.png", "mpfb_lips.jpg", "mpfb_eyelids.jpg", "mpfb_inside-mouth.jpg"):
        shutil.copyfile(masks / name, materials / name)
    textures = {"enamel": "teeth/teeth_base/teeth.png", "iris": "eyes/materials/lightblue_eye.png",
                "brows": "eyebrows/eyebrow001/eyebrow001.png", "lashes": "eyelashes/eyelashes01/eyelashes01.png"}
    for k in ("female", "male"):
        textures[k] = f"skins/young_caucasian_{k}/young_lightskinned_{k}_diffuse.png"
    for name, src in textures.items():
        shutil.copyfile(assets / src, materials / (name+".png"))
    print(f"hm08  {len(retained)} vertices  {len(faces)} triangles  {len(mouth['faces'])} oral triangles  {fingerprint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Extracted MakeHuman system assets directory")
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "openhuman")
    args = parser.parse_args()
    prepare(args.assets, args.dest)
