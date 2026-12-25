"""Proper non-adjacent triangle intersections for model validation."""
import numpy as np
from scipy.spatial import cKDTree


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
