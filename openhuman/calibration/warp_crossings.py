"""Optional Warp acceleration of the same proper-intersection test as geometry.crossings."""
import numpy as np
import warp as wp


@wp.func
def _crosses(a: wp.vec3i, b: wp.vec3i, points: wp.array(dtype=wp.vec3)):
    o = wp.vec3d(points[b[0]])
    u = wp.vec3d(points[b[1]]) - o
    v = wp.vec3d(points[b[2]]) - o
    n = wp.cross(u, v)
    eps = wp.float64(1.e-6)
    limit = wp.float64(1.) - eps
    for k in range(3):
        p = wp.vec3d(points[a[k]])
        d = p - wp.vec3d(points[a[(k+2) % 3]])
        l = p - o
        det = wp.dot(n, d)
        if det != wp.float64(0.):
            t = wp.dot(n, l) / det
            if t > eps and t < limit:
                g = wp.cross(l, d)
                x = -wp.dot(g, v) / det
                y = wp.dot(g, u) / det
                if x > eps and y > eps and x+y < limit:
                    return True
    return False


@wp.kernel
def _query(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
           eyes: wp.array(dtype=int), bad: wp.array(dtype=int)):
    i = wp.tid()
    a = faces[i]
    p, q, r = points[a[0]], points[a[1]], points[a[2]]
    lower = wp.min(wp.min(p, q), r)
    upper = wp.max(wp.max(p, q), r)
    query = wp.mesh_query_aabb(mesh, lower, upper)
    for j in query:
        if j <= i or eyes[i] != eyes[j]:
            continue
        b = faces[j]
        shared = bool(False)
        for k in range(3):
            shared = shared or a[k] == b[0] or a[k] == b[1] or a[k] == b[2]
        if not shared and (_crosses(a, b, points) or _crosses(b, a, points)):
            wp.atomic_add(bad, 0, 1)


class Counter:
    def __init__(self, arch, eyes, device=None):
        device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.device = device
        self.eyes = wp.array((eyes > 0).astype(np.int32), dtype=int, device=device)
        self.faces = wp.array(arch.faces, dtype=wp.vec3i, device=device)
        self.points = wp.array(arch.vertices, dtype=wp.vec3, device=device)
        self.mesh = wp.Mesh(self.points, wp.array(arch.faces.ravel(), dtype=int, device=device))
        self.result = wp.zeros(1, dtype=int, device=device)

    def __call__(self, vertices):
        self.points.assign(np.ascontiguousarray(vertices, dtype=np.float32))
        self.mesh.refit()
        self.result.zero_()
        wp.launch(_query, len(self.faces), [self.mesh.id, self.points, self.faces, self.eyes, self.result],
                  device=self.device)
        return int(self.result.numpy()[0])
