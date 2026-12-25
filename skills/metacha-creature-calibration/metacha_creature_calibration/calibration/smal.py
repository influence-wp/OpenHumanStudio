"""Source-specific bind preparation for SMAL v1.0."""
import numpy as np

from .checks import rest_positions
from .identity import adjacency, crossings, normals
from .smal_eyes import rebuild_orbits


def rotate_jaw(v, pivot, weights, angle):
    """Rotation about the transverse mandibular hinge, weighted per vertex."""
    y, z = (v[:, 1:] - pivot[1:]).T
    c, s = np.cos(angle * weights), np.sin(angle * weights)
    out = v.copy()
    out[:, 1] = pivot[1] + c*y - s*z
    out[:, 2] = pivot[2] + s*y + c*z
    return out


def prepare_smal(dataset, evaluation, info):
    """Standardize the open-mouth reference, preserving the source jaw bone."""
    a = dataset.archetype
    f, mirror, v = a.faces, a.symmetry_vertex_map, a.vertices
    skin = a.default_skin_weights
    walk = adjacency(f, len(v))
    w = skin[:, 32].copy()
    for _ in range(3):
        w = .55*w + .45*(walk @ w)
    w = (.5*(w + w[mirror])).astype(np.float32)
    w = np.minimum(w, skin[:, 16] + skin[:, 32])
    skin[:, 16] += skin[:, 32] - w
    skin[:, 32] = w
    # Separate the nearly coincident medial and lateral walls of the upper lip.
    boundary = np.array([170, 914, 921, 922, 923, 924, 1038, 944, 952, 953])
    normal = np.zeros_like(v)
    np.add.at(normal, f.ravel(), np.repeat(normals(v, f), 3, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
    offset = np.zeros_like(v)
    offset[boundary] = .0015 * normal[boundary]
    offset[mirror[boundary]] = offset[boundary] * [-1, 1, 1]
    a.landmarks.update(jaw_pivot=1850, palate=1859, chin=11, corner_l=763, corner_r=int(mirror[763]))
    # Outer lip surfaces, distinct from the palate and the inner oral commissure.
    a.landmarks.update(lip_corner_l=1867, lip_corner_r=int(mirror[1867]), upper_lip=1861, lower_lip=29,
                       muzzle_l=1057, muzzle_r=int(mirror[1057]))
    touched = f[(w[f].max(1) > 0) | np.any(offset[f] != 0, axis=(1, 2))]
    vicinity = f[(np.linalg.norm(v - v[1850], axis=1)[f] < .29).any(1)]

    def close(u):
        def angle(index):
            y, z = u[index, 1:] - u[1850, 1:]
            return np.arctan2(y, z)
        amount = max(0., angle(1859) - angle(11) - .18)
        original = normals(u, touched)
        for gain in (1., .9, .8, .65, .5, .25, 0.):
            candidate = rotate_jaw(u + offset, u[1850], w, -amount * gain)
            if (original * normals(candidate, touched)).sum(1).min() > 0 and not crossings(candidate, vicinity):
                return candidate, float(amount * gain)
        raise ValueError("Unsupported SMAL mouth geometry")

    a.vertices, info["bind_jaw_radians"] = close(v)
    j = rest_positions(a.skeleton)
    a.skeleton.rest_local_translations[32] = a.vertices[1850] - j[16]
    for sample in dataset.samples + evaluation:
        sample.neutral_vertices, angle = close(sample.neutral_vertices)
        sample.world_joints[32] = sample.neutral_vertices[1850]
        info["registrations"][sample.sample_id]["jaw_radians"] = angle
    rebuild_orbits(dataset, evaluation)
    # The prepared jaw pivot is exactly one registered vertex in every identity.
    a.skeleton.surface_joint_vertex_map[32] = a.landmarks["jaw_pivot"]
    info["diagonal_changes"] = improve_diagonals(dataset)


def improve_diagonals(dataset):
    """Re-triangulate flat slivers without moving a single registered vertex."""
    a = dataset.archetype
    points = np.concatenate([a.vertices[None], dataset.neutral_vertices_array()])
    faces = a.faces
    adjacent = {}
    for i, row in enumerate(faces):
        for j in range(3):
            adjacent[row[j], row[(j+1) % 3]] = (i, row[(j+2) % 3])

    def measure(x):
        sides = x - np.roll(x, -1, axis=-2)
        normal = np.cross(sides[..., 0, :], sides[..., 1, :])
        length = np.linalg.norm(normal, axis=-1)
        quality = (2*np.sqrt(3)*length) / np.square(sides).sum((-1, -2))
        return normal / np.maximum(length[..., None], 1e-15), quality

    _, quality = measure(a.vertices[faces])
    used = set()
    for i in np.argsort(quality):
        if quality[i] > .18:
            break
        if i in used or faces[i].max() >= a.landmarks["orbit_l"]:
            continue
        x = a.vertices[faces[i]]
        edge = np.argmax(np.linalg.norm(x - np.roll(x, -1, axis=0), axis=1))
        p, q, r = np.roll(faces[i], -edge)
        k, s = adjacent[q, p]
        if k in used or (s, r) in adjacent or s >= a.landmarks["orbit_l"]:
            continue
        candidate = [[p, s, r], [s, q, r]]
        n, score = measure(points[:, [list(faces[i]), list(faces[k]), *candidate]])
        if (np.min((n * n[:, 1:2]).sum(-1)) > .94
                and np.all(score[:, 2:].min(1) > score[:, :2].min(1) * 1.25)):
            faces[[i, k]] = candidate
            adjacent[r, s] = adjacent[s, r] = (i, p)
            used.update([i, k])
    return len(used) // 2


def tail_weights(arch):
    """Bernstein interpolation over the straight SMAL tail, including the pelvis pivot."""
    from scipy.special import comb
    w = arch.identity_weights
    chain = [0, *range(25, 32)]
    j = rest_positions(arch.skeleton)[chain]
    d = j[-1] - j[0]
    d /= np.linalg.norm(d)
    origin = .5 * (j[0] + j[1])
    t = (arch.vertices - origin) @ d
    support = w[:, 25:32].sum(1)
    selected = (t > 0) & (support > 1e-4)
    t = t[selected, None] / t.max()
    k = np.arange(len(chain))
    phi = comb(7, k) * t**k * (1 - t)**(7 - k)
    w[:, 0] += support
    w[:, 25:32] = 0
    mask = np.ix_(selected, chain)
    blend = np.minimum(1., support[selected, None] / .05)
    w[mask] = (1 - blend)*w[mask] + blend * w[mask].sum(1, keepdims=True) * phi
