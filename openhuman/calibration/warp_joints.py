"""Reusable accelerated closest-point queries for closed shells."""
import warp as wp


@wp.kernel
def _signed(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), distance: wp.array(dtype=float)):
    i = wp.tid()
    p = points[i]
    q = wp.mesh_query_point(mesh, p, 1.e6)
    if q.result:
        delta = p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        distance[i] = wp.length(delta) * q.sign
    else:
        distance[i] = 1.e6


class Distance:
    def __init__(self, v, faces, count):
        self.points = wp.array(v, dtype=wp.vec3)
        self.mesh = wp.Mesh(self.points, wp.array(faces.ravel(), dtype=int))
        self.queries = wp.empty(count, dtype=wp.vec3)
        self.values = wp.empty(count, dtype=float)

    def __call__(self, v, joints):
        self.points.assign(v)
        self.mesh.refit()
        self.queries.assign(joints)
        wp.launch(_signed, len(joints), [self.mesh.id, self.queries, self.values])
        return self.values.numpy()
