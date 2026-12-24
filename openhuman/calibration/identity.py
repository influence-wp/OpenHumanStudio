"""Geometry checks and rest-space registration shared by the neutral datasets."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import crossings


def adjacency(faces, size):
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a = csr_matrix((np.ones(len(edges)), edges.T), shape=(size, size))
    a = a + a.T
    return diags(1 / np.maximum(a.sum(1).A1, 1)) @ a


def spatial_filter(vertices, sigma):
    """Average displacements in bind space. Nearby sheets share a smooth velocity."""
    tree = cKDTree(vertices)
    kernel = tree.sparse_distance_matrix(tree, 3 * sigma, output_type="coo_matrix").tocsr()
    kernel.data = np.exp(-.5 * (kernel.data / sigma) ** 2)
    return diags(1 / kernel.sum(1).A1) @ kernel


def mirror_indices(vertices):
    v = vertices.astype(float)
    ids = cKDTree(v).query(v * [-1, 1, 1])[1]
    if not np.array_equal(ids[ids], np.arange(len(v))):
        raise ValueError("Expected a bijective bilateral vertex correspondence")
    return ids.astype(np.int32)


def symmetric(v, mirror):
    return ((v + v[mirror] * [-1, 1, 1]) * .5).astype(np.float32)


def identity_weights(arch, sigma):
    """Extend bone translations along shafts. Keep the original pose weights intact."""
    from .checks import rest_positions
    sk, plan = arch.skeleton, arch.joint_plan
    names = sk.joint_names
    j = rest_positions(sk)
    w = arch.default_skin_weights
    weights = w.copy()
    for end, parent in enumerate(sk.parent_indices):
        if parent < 0 or sk.parent_indices.count(parent) != 1:
            continue
        endpoint = plan.followers.get(names[end], names[end])
        if plan.limits.get(plan.owners.get(endpoint)) != 1:
            continue
        axis = j[end] - j[parent]
        t = ((arch.vertices - j[parent]) @ axis) / max(axis @ axis, 1e-12)
        share = w[:, parent] * np.clip(t, 0, 1)
        weights[:, parent] -= share
        weights[:, end] += share
    mirror = [names.index(plan.mirrors.get(n, n)) for n in names]
    weights = spatial_filter(arch.vertices, sigma) @ weights
    return (.5 * (weights + weights[arch.symmetry_vertex_map][:, mirror])).astype(np.float32)


def ground_quadruped(sample, front, rear):
    """Find the common support plane by a rigid pitch rotation, preserving all lengths."""
    v = sample.neutral_vertices
    for _ in range(6):
        a = front[v[front, 1].argmin()]
        b = rear[v[rear, 1].argmin()]
        y, z = v[a, 1:] - v[b, 1:]
        if abs(y) < 1e-6:
            break
        rot = np.array([[z, y], [-y, z]]) / np.hypot(y, z)
        for pts in (v, sample.world_joints):
            pts[:, 1:] = pts[:, 1:] @ rot
    y0 = v[:, 1].min()
    v[:, 1] -= y0
    sample.world_joints[:, 1] -= y0


def normals(v, faces):
    a, b, c = v[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def eye_components(arch):
    """Mark only disconnected ocular surfaces, not arbitrary cross-component collisions."""
    f, w, names = arch.faces, arch.default_skin_weights, arch.skeleton.joint_names
    components = connected_components(adjacency(f, len(w)), directed=False)[1]
    labels = np.zeros(len(w), dtype=np.int32)
    for index, name in enumerate(names):
        if name not in ("eye.L", "eye.R"):
            continue
        ids = components == components[w[:, index].argmax()]
        if w[ids, index].mean() > .9 and ids.sum() < .1 * len(w):
            labels[ids] = index + 1
    return labels[f[:, 0]]


def separate_contacts(pairs, eyes):
    """Report expected eye/socket contacts separately. Keep same-organ intersections."""
    return [(i, j) for i, j in pairs if (eyes[i] == 0) == (eyes[j] == 0)]


def intersection_counter(arch):
    """Build one reusable broad-phase hierarchy per editor, or use the NumPy test."""
    eyes = eye_components(arch)
    try:
        from .warp_crossings import Counter
    except ImportError:
        return lambda v: len(separate_contacts(crossings(v, arch.faces), eyes))
    return Counter(arch, eyes)


def repair_template(arch, eyes):
    """Local fairing of the shared template, retaining vertex order and connectivity."""
    v, f = arch.vertices.astype(float), arch.faces
    walk = adjacency(f, len(v))
    counts = []
    for _ in range(12):
        pairs = separate_contacts(crossings(v, f), eyes)
        counts.append(len(pairs))
        if not pairs:
            return v, counts
        mask = np.zeros(len(v))
        mask[f[np.array(pairs)].ravel()] = 1
        mask = np.maximum(mask, walk @ mask)
        mask = np.maximum(mask, walk @ mask)
        v += (.6 * mask[:, None]) * (walk @ v - v)
    raise ValueError(f"Unresolved template intersections: {counts}")


def register_identities(dataset, evaluation, *, regressor=None):
    """Transfer only neutral identity displacements onto a common valid rest mesh."""
    arch = dataset.archetype
    v, f = arch.vertices, arch.faces
    mirror = mirror_indices(v)
    arch.symmetry_vertex_map = mirror
    eyes = eye_components(arch)
    base, counts = repair_template(arch, eyes)
    base = symmetric(base, mirror)
    n0 = normals(base, f)
    smal = regressor is not None
    sigma = .04 if smal else .009
    kernel = spatial_filter(base, sigma)
    report = dict(template_crossings=counts, sigma=sigma, registrations={})
    for sample in dataset.samples + evaluation:
        d = kernel @ (sample.neutral_vertices - v)
        d = symmetric(d, mirror)
        # Backtrack the source beta ray only if a sample folds or self-penetrates.
        for gain in (1., .90, .80, .70, .60, .50, .40, .30):
            u = base + d * gain
            u[:, 1] -= u[:, 1].min()
            if np.any((normals(u, f) * n0).sum(1) <= 0):
                continue
            if not separate_contacts(crossings(u, f), eyes):
                break
        else:
            raise ValueError(f"Cannot register {sample.sample_id} without folds")
        report["registrations"][sample.sample_id] = dict(
            gain=gain, rms=float(np.sqrt(np.mean((sample.neutral_vertices - u)**2))))
        if smal:
            sample.world_joints = (regressor @ u).astype(np.float32)
        else:
            if gain < 1:
                from .checks import rest_positions
                rest = rest_positions(arch.skeleton)
                sample.world_joints = rest + gain * (sample.world_joints - rest)
            sample.world_joints[:, 1] += float((base + d * gain)[:, 1].min()) * -1
        sample.neutral_vertices = u
    arch.vertices = base
    return report
