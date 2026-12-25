"""Local facial controls read only from the reviewed, attached head."""
import numpy as np
from scipy.spatial.distance import cdist


class LandmarkField:
    """Compact C2 fields in the canonical volume. Nearby sheets share the displacement."""

    def __init__(self, head):
        self.handles = {}
        self.indices = {}
        self.peers = {}
        self.fields = {}
        self.limits = {}
        regions = {r.name for r in head.regions}
        for name, i in head.landmarks.items():
            kind, _, tag = name.partition(".")
            if kind not in ("handle", "detail") or "." not in name:
                continue
            group, sep, label = tag.partition(".")
            layer = self.indices if kind == "detail" else self.handles
            if (group not in regions or "/" in tag or bool(sep) != (kind == "detail")
                    or (sep and (not label or "." in label)) or not 0 <= i < head.num_vertices
                    or head.attachment_weights[i] <= 0 or i in layer.values()):
                raise ValueError(f"Invalid calibrated control: {name}")
            layer[tag] = i
        if not self.indices:
            return
        verts = head.vertices
        span = np.ptp(verts, axis=0).max()
        ids = np.array(list(self.indices.values()))
        distances = cdist(verts[ids], verts)
        spacing = distances[:, ids]
        np.fill_diagonal(spacing, np.inf)
        radii = np.clip(3 * spacing.min(1), .095 * span, .24 * span)
        limits = .22 * radii
        # The kernel reaches half height near t=.31. Include about two neighbour
        # rings in sparse areas without increasing the allowed displacement.
        k = min(18, len(verts) - 1)
        support = np.partition(distances, k, axis=1)[:, k] / .31
        radii = np.maximum(radii, np.minimum(support, .55 * span))
        tags = {i: tag for tag, i in self.indices.items()}
        mirror = head.symmetry_vertex_map
        for tag, i, d, r, limit in zip(self.indices, ids, distances, radii, limits):
            t = np.minimum(1., d / r)
            self.fields[tag] = ((1-t)**4 * (4*t+1)).astype(np.float32)
            self.limits[tag] = float(limit)
            if mirror is not None and mirror[i] != i:
                if mirror[i] not in tags:
                    raise ValueError(f"Missing mirrored landmark: {tag}")
                self.peers[tag] = tags[mirror[i]]
        self.fade = head.attachment_weights

    def displace(self, offsets, symmetric):
        result = np.zeros((len(self.fade), 3), dtype=np.float32)
        for tag, xyz in offsets.items():
            i = self.indices[tag]
            w = self.fields[tag]
            peer = self.peers.get(tag)
            if symmetric and peer:
                # Normalize overlapping mirror kernels at the picked vertex.
                other = self.fields[peer]
                signs = np.array([-1., 1., 1.], dtype=np.float32)
                delta = xyz / (self.fade[i] * (1 + signs * other[i]))
                result += (w[:, None] + other[:, None]*signs) * delta
            else:
                delta = xyz / self.fade[i]
                if symmetric:
                    delta[0] = 0
                result += w[:, None] * delta
        return result
