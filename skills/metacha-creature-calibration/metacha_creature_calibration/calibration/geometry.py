"""Local geometry evidence. Proper crossings exclude shared edges and coplanar contact."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .checks import region_weights, rest_positions


def _interval(tri, distance, axis):
    # Project the segment cut by the opposite plane onto the dominant line axis.
    x = np.take_along_axis(tri, axis[:, None, None], axis=2)[:, :, 0]
    other = np.roll(distance, 1, axis=1)
    cut = (distance > 0) != (other > 0)
    t = np.divide(distance, distance-other, where=cut, out=np.zeros_like(distance))
    p = x + t*(np.roll(x, 1, axis=1)-x)
    return np.where(cut, p, np.inf).min(1), np.where(cut, p, -np.inf).max(1)


def _straddles(distance):
    lo, hi = distance.min(1), distance.max(1)
    return np.minimum(-lo, hi) > 1.e-6 * (hi-lo)


def crossings(vertices, faces):
    tri = vertices[faces].astype(float)
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    lo, hi = tri.min(1), tri.max(1)
    center, radius = (lo+hi)/2, np.linalg.norm(hi-lo, axis=1)/2
    groups = np.frexp(radius)[1]
    hits = []
    tree = cKDTree(center)
    for group in np.unique(groups):
        subset = np.flatnonzero(groups == group)
        # Query smaller neighbors once per pair. Exact AABB filter before edge tests.
        for start in range(0, len(subset), 2048):
            ids = subset[start:start+2048]
            near = tree.query_ball_point(center[ids], radius[ids]*2)
            i = np.repeat(ids, [len(x) for x in near])
            j = np.concatenate(near)
            valid = ((radius[j] < radius[i]) | ((radius[j] == radius[i]) & (j < i)))
            valid &= ((hi[i] >= lo[j]) & (lo[i] <= hi[j])).all(1)
            i, j = i[valid], j[valid]
            valid = ~(faces[i, :, None] == faces[j, None, :]).any((1, 2))
            i, j = i[valid], j[valid]
            a, b = tri[i], tri[j]
            da = np.einsum("ijk,ik->ij", a-b[:, :1], normals[j])
            db = np.einsum("ijk,ik->ij", b-a[:, :1], normals[i])
            mask = _straddles(da) & _straddles(db)
            if not mask.any():
                continue
            i, j = i[mask], j[mask]
            # Mirrored triangles can intersect along an interior segment with
            # both endpoints on edges of both faces. Only a point is contact.
            axis = np.abs(np.cross(normals[i], normals[j])).argmax(1)
            a0, a1 = _interval(a[mask], da[mask], axis)
            b0, b1 = _interval(b[mask], db[mask], axis)
            overlap = np.minimum(a1, b1) - np.maximum(a0, b0)
            hit = overlap > 1.e-6 * np.maximum(a1-a0, b1-b0)
            hits.extend(np.stack([i[hit], j[hit]], 1).tolist())
    return hits


def inspect_geometry(arch):
    v, f, sk = arch.vertices, arch.faces, arch.skeleton
    w = region_weights(arch)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    graph = csr_matrix((np.ones(len(edges)), edges.T), shape=(len(v), len(v)))
    stats = {}
    for k, region in enumerate(arch.regions):
        values = w[:, k]
        active = (values > 0) & (values >= .5*values.max())
        jump = np.abs(w[edges[:, 0], k] - w[edges[:, 1], k])
        stats[region.name] = dict(components=connected_components(graph[active][:, active], directed=False)[0],
                                  coverage=float((values >= .05).mean()),
                                  tail_mass=float(values[values < .05].sum() / max(values.sum(), 1e-12)),
                                  peak_jump=float(jump.max()), edge=edges[jump.argmax()].tolist())
    drift = {}
    if sk is not None:
        joints = rest_positions(sk)
        drift = {sk.joint_names[i]: float(np.linalg.norm(joints[i]-v[j]))
                 for i, j in sk.surface_joint_vertex_map.items()}
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    # Translate each subtree by 10% of its proximal segment using the actual bind weights.
    probes = {}
    if sk is not None and arch.default_skin_weights is not None:
        sw = arch.default_skin_weights.copy()
        for i in reversed(range(1, sk.num_joints)):
            sw[:, sk.parent_indices[i]] += sw[:, i]
        for i in sk.core_joint_indices or range(sk.num_joints):
            if not i:
                continue
            segment = joints[i] - joints[sk.parent_indices[i]]
            if np.linalg.norm(segment) < 1e-8:
                continue
            counts = []
            for sign in (-1, 1):
                q = v + (.1*sign*segment) * sw[:, i, None]
                p, r, t = q[f].transpose(1, 0, 2)
                counts.append(int(((np.cross(r-p, t-p)*n).sum(1) < 0).sum()))
            probes[sk.joint_names[i]] = counts
    return dict(uncovered=int((w.sum(1) == 0).sum()), regions=stats,
                surface_drift=drift, reversed_normals=probes, crossings=crossings(v, f),
                degenerate_faces=np.flatnonzero(np.linalg.norm(n, axis=1) == 0).tolist())
