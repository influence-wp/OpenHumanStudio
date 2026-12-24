"""Proper non-adjacent triangle intersections for model validation."""
import numpy as np
from scipy.spatial import cKDTree


def crossings(vertices, faces):
    tri = vertices[faces].astype(float)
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
            hit = np.zeros(len(i), bool)
            for a, b in ((i, j), (j, i)):
                p = tri[a]
                o, u, v = tri[b].transpose(1, 0, 2)
                u, v = u-o, v-o
                d = p - np.roll(p, 1, axis=1)
                l = p - o[:, None]
                n, g = np.cross(u, v)[:, None], np.cross(l, d)
                det = (n*d).sum(2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = -(g*v[:, None]).sum(2)/det
                    y = (g*u[:, None]).sum(2)/det
                    t = (n*l).sum(2)/det
                    hit |= ((x > 1e-6) & (y > 1e-6) & (x+y < 1-1e-6) & (t > 1e-6) & (t < 1-1e-6)).any(1)
            hits.extend(np.stack([i[hit], j[hit]], 1).tolist())
    return hits
