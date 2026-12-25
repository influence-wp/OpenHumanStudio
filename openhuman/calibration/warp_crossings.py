"""Optional Warp acceleration of the same proper-intersection test as geometry.crossings."""
import numpy as np
import warp as wp


@wp.func
def _straddles(d: wp.vec3d):
    lo, hi = wp.min(d[0], wp.min(d[1], d[2])), wp.max(d[0], wp.max(d[1], d[2]))
    return wp.min(-lo, hi) > wp.float64(1.e-6)*(hi-lo)


@wp.func
def _interval(x: wp.vec3d, d: wp.vec3d):
    low = wp.max(x[0], wp.max(x[1], x[2]))
    high = wp.min(x[0], wp.min(x[1], x[2]))
    zero = wp.float64(0.)
    for i in range(3):
        j = (i + 1) % 3
        if (d[i] > zero) != (d[j] > zero):
            p = x[i] + d[i]/(d[i]-d[j])*(x[j]-x[i])
            low, high = wp.min(low, p), wp.max(high, p)
    return wp.vec2d(low, high)


@wp.func
def _crosses(a: wp.vec3i, b: wp.vec3i, points: wp.array(dtype=wp.vec3)):
    x, y, z = wp.vec3d(points[a[0]]), wp.vec3d(points[a[1]]), wp.vec3d(points[a[2]])
    u, v, w = wp.vec3d(points[b[0]]), wp.vec3d(points[b[1]]), wp.vec3d(points[b[2]])
    nb = wp.cross(v-u, w-u)
    da = wp.vec3d(wp.dot(x-u, nb), wp.dot(y-u, nb), wp.dot(z-u, nb))
    if not _straddles(da):
        return False
    na = wp.cross(y-x, z-x)
    db = wp.vec3d(wp.dot(u-x, na), wp.dot(v-x, na), wp.dot(w-x, na))
    if not _straddles(db):
        return False
    line = wp.cross(na, nb)
    k = int(0)
    if wp.abs(line[1]) > wp.abs(line[k]):
        k = 1
    if wp.abs(line[2]) > wp.abs(line[k]):
        k = 2
    s = _interval(wp.vec3d(x[k], y[k], z[k]), da)
    t = _interval(wp.vec3d(u[k], v[k], w[k]), db)
    overlap = wp.min(s[1], t[1]) - wp.max(s[0], t[0])
    return overlap > wp.float64(1.e-6) * wp.max(s[1]-s[0], t[1]-t[0])


@wp.kernel
def _query(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
           eyes: wp.array(dtype=int), bad: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i)):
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
        if not shared and _crosses(a, b, points):
            slot = wp.atomic_add(bad, 0, 1)
            if slot < pairs.shape[0]:
                pairs[slot] = wp.vec2i(i, j)


class Counter:
    def __init__(self, arch, eyes, device=None):
        device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.device = device
        self.eyes = wp.array((eyes > 0).astype(np.int32), dtype=int, device=device)
        self.faces = wp.array(arch.faces, dtype=wp.vec3i, device=device)
        self.points = wp.array(arch.vertices, dtype=wp.vec3, device=device)
        self.mesh = wp.Mesh(self.points, wp.array(arch.faces.ravel(), dtype=int, device=device))
        self.result = wp.zeros(1, dtype=int, device=device)
        self.hits = wp.empty(0, dtype=wp.vec2i, device=device)

    def __call__(self, vertices):
        self.points.assign(np.ascontiguousarray(vertices, dtype=np.float32))
        self.mesh.refit()
        self.result.zero_()
        wp.launch(_query, len(self.faces), [self.mesh.id, self.points, self.faces, self.eyes, self.result, self.hits],
                  device=self.device)
        return int(self.result.numpy()[0])

    def pairs(self, vertices):
        """Opt into triangle IDs for detailed diagnostics. Never truncate a crowded frame."""
        count = self(vertices)
        if count > len(self.hits):
            self.hits = wp.empty(max(count, 1024), dtype=wp.vec2i, device=self.device)
            count = self(vertices)
        return self.hits.numpy()[:count].copy() if count else np.empty((0, 2), dtype=int)
