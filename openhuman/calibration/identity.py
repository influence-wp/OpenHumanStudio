"""Mesh operators for the trained neutral editor."""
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
