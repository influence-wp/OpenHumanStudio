"""SMAL v1.0 orbital retopology. The original mesh has closed, deeply folded eye sockets."""
import numpy as np

from .identity import adjacency

# Left orbital rim, medial to lateral over the brow, then back below the eye.
_RIM = np.array([1028, 709, 653, 721, 722, 716, 648, 647, 642, 641, 649, 652,
                 891, 890, 1165, 1191, 1188, 1076, 1027])
HALF = 16
ROWS = 8


def _frame(rim):
    x = rim[7] - rim[0]
    y = rim[3] + rim[4] - rim[10] - rim[11]
    z = np.cross(x, y)
    z *= np.linalg.norm(x) / np.linalg.norm(z)
    y = np.cross(z, x) / np.linalg.norm(x)
    return (rim[0] + rim[7]) * .5, .5 * np.stack([x, y, z])


def _surface():
    """A continuous corneal cap between two lid margins, attached by two skin loops."""
    theta = np.pi * np.arange(2 * HALF) / HALF
    x, y = -np.cos(theta), np.sin(theta)
    border = np.arange(HALF + 1)
    points = []
    for rx, top, bottom, depth in ((.81, .55, .48, .01), (.70, .406, .31, .13), (.64, .335, .235, .09)):
        h = np.where(y > 0, top, bottom) * y
        points.append(np.column_stack([rx*x, h + .07*x, depth + .27*y*y - .9*h*h]))
    # The eye corners are shared by every row. No duplicated seam vertices.
    upper = points[-1][border]
    lower = points[-1][(-border) % (2*HALF)]
    for t in np.arange(1, ROWS) / ROWS:
        p = (1 - t)*upper + t*lower
        p[:, 2] += .95*t*(1-t)*(upper[:, 1]-lower[:, 1])**2
        points.append(p[1:-1])
    return np.concatenate(points)


def eye_rows():
    n = 2*HALF
    ids = 2*n + np.arange(HALF + 1)
    rows = np.empty((ROWS + 1, HALF + 1), dtype=np.int32)
    rows[0] = ids
    rows[-1] = 2*n + (-ids) % n
    rows[1:-1, 0] = ids[0]
    rows[1:-1, -1] = ids[-1]
    rows[1:-1, 1:-1] = np.arange((HALF - 1)*(ROWS - 1)).reshape(ROWS-1, HALF-1) + 3*n
    return rows


def _triangles(rim, indices, start):
    origin, basis = _frame(rim)
    u, v, _ = ((rim - origin) @ basis.T).T
    angles = np.unwrap(np.arctan2(v, -u))
    n = 2*HALF
    faces = []
    # Zipper the unequal loops in angular order. Both loops run clockwise.
    a = b = 0
    while a < len(rim) or b < n:
        i, j = indices[a % len(rim)], start + b % n
        if b == n or (a < len(rim) and (angles[a+1] if a+1 < len(rim) else 2*np.pi) <= 2*np.pi*(b+1)/n):
            a += 1
            faces.append((i, j, indices[a % len(rim)]))
        else:
            b += 1
            faces.append((i, j, start + b % n))
    for k in (start, start+n):
        for i in range(n):
            j = (i+1) % n
            faces.extend([(k+i, k+n+i, k+j), (k+j, k+n+i, k+n+j)])
    rows = eye_rows() + start
    for top, bottom in zip(rows, rows[1:]):
        for a, b, c, d in zip(top, top[1:], bottom, bottom[1:]):
            if a != c:
                faces.append((a, c, b))
            if b != d:
                faces.append((b, c, d))
    return np.array(faces, dtype=np.int32)


def rebuild_orbits(dataset, validation):
    """Replace only the interior of each calibrated rim. Retain all other source vertices."""
    arch = dataset.archetype
    mirror, faces = arch.symmetry_vertex_map, arch.faces
    walk = adjacency(faces, arch.num_vertices)
    inside = np.zeros(arch.num_vertices, dtype=bool)
    inside[1092] = True
    while True:
        grown = inside | (walk @ inside > 0)
        grown[_RIM] = False
        if np.array_equal(inside, grown):
            break
        inside = grown
    if inside.sum() > 150 or np.any(inside & inside[mirror]):
        raise ValueError("Unexpected SMAL orbital topology")
    keep = ~(inside | inside[mirror])
    remap = np.cumsum(keep).astype(np.int32) - 1
    pts = _surface()
    start = int(keep.sum())
    left = np.arange(start, start + len(pts))
    right = left + len(pts)
    partner = np.r_[remap[mirror[keep]], right, left].astype(np.int32)
    new = _triangles(arch.vertices[_RIM], remap[_RIM], start)
    arch.faces = np.vstack([remap[faces[keep[faces].all(1)]], new, partner[new[:, ::-1]]])
    arch.landmarks = {key: int(remap[i]) for key, i in arch.landmarks.items()}
    arch.landmarks.update(orbit_l=start, orbit_r=start + len(pts))
    transition = left[:4*HALF]
    smooth = adjacency(arch.faces, len(partner))[transition]

    def rebuild(v):
        origin, basis = _frame(v[_RIM])
        u = np.vstack([v[keep], origin + pts @ basis, np.zeros_like(pts)])
        for _ in range(3):
            u[transition] += .55 * (smooth @ u - u[transition])
        u[right] = u[left] * [-1, 1, 1]
        return u.astype(np.float32)

    arch.vertices = rebuild(arch.vertices)
    arch.symmetry_vertex_map = partner
    sw = np.zeros((2*len(pts), arch.skeleton.num_joints), dtype=np.float32)
    sw[:, arch.skeleton.joint_names.index("head")] = 1
    arch.default_skin_weights = np.vstack([arch.default_skin_weights[keep], sw])
    for sample in dataset.samples + validation:
        sample.neutral_vertices = rebuild(sample.neutral_vertices)
