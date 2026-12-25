"""Distances in millimetres from bind joints to the corresponding closed skin."""
import numpy as np
from scipy.sparse.csgraph import connected_components

from .identity import adjacency, eye_components


def shells(arch):
    sk = arch.skeleton
    groups = connected_components(adjacency(arch.faces, arch.num_vertices), directed=False)[1]
    outer = np.bincount(groups).argmax()
    regions = {outer: []}
    eyes = eye_components(arch)
    for i in range(sk.num_joints):
        match = np.flatnonzero(eyes == i+1)
        k = groups[arch.faces[match[0], 0]] if len(match) else outer
        regions.setdefault(k, []).append(i)
    for group, index in regions.items():
        faces = arch.faces[groups[arch.faces[:, 0]] == group]
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if len(unique) == 0 or np.any(counts != 2) or len(np.unique(edges, axis=0)) != len(edges):
            raise ValueError("Joint containment requires closed, consistently oriented shells")
        vertices, ids = np.unique(faces, return_inverse=True)
        yield vertices, ids.reshape(-1, 3), index


class _CPU:
    def __init__(self, v, faces, count):
        self.faces = faces

    def __call__(self, v, joints):
        from scipy.spatial import cKDTree
        from trimesh.triangles import closest_point
        tri = v[self.faces].astype(float)
        centroids = tri.mean(axis=1)
        radius = np.linalg.norm(tri - centroids[:, None], axis=2).max()
        nearest = cKDTree(v).query(joints)[0]
        candidates = cKDTree(centroids).query_ball_point(joints, nearest + radius + 1e-8)
        out = []
        for point, ids in zip(joints, candidates):
            t = tri[ids]
            delta = point - closest_point(t, np.broadcast_to(point, (len(t), 3)).astype(float))
            dist = np.linalg.norm(delta, axis=1)
            k = dist.argmin()
            a, b, c = t[k]
            out.append(dist[k] if delta[k] @ np.cross(b-a, c-a) > 0 else -dist[k])
        return np.array(out)


class JointDistance:
    def __init__(self, arch):
        try:
            from .warp_joints import Distance
        except ImportError:
            Distance = _CPU
        self.joints = arch.skeleton.num_joints
        self.parts = [(vertices, index, Distance(arch.vertices[vertices], ids, len(index)))
                      for vertices, ids, index in shells(arch)]

    def __call__(self, v, j):
        out = np.zeros(self.joints)
        for ids, index, distance in self.parts:
            out[index] = distance(v[ids], j[index])
        return out * 1000
