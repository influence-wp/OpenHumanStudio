"""Add weighted surface joints to the registered SMAL v1.0 head and body."""
import numpy as np
from scipy.sparse.csgraph import dijkstra

from .checks import rest_positions
from .identity import adjacency
from .smal_eyes import HALF, ROWS, eye_rows


def _supports(h):
    # Radii in metres on the SMAL reference, measured along mesh edges.
    lm = h.landmarks
    orbit = lm["orbit_l"]
    left = [
        ("brow", lm["brow_l"], .050),
        ("eyelid_upper", orbit + 2*HALF + HALF//2, .020),
        ("eyelid_lower", orbit + 2*HALF + 3*HALF//2, .020),
        ("eye_surface", orbit + eye_rows()[ROWS//2, HALF//2], .017),
        ("ear", lm["ear_l"], .092),
        ("cheek", lm["cheek_l"], .070),
        ("muzzle", lm["muzzle_l"], .056),
        ("lip_corner", lm["lip_corner_l"], .040),
    ]
    for part, i, radius in left:
        yield "bd_" + part + "_l", "head", i, radius
        yield "bd_" + part + "_r", "head", h.symmetry_vertex_map[i], radius
    yield "bd_nose_tip", "head", lm["nose_tip"], .046
    yield "bd_upper_lip", "head", lm["upper_lip"], .039
    yield "bd_lower_lip", "jaw", lm["lower_lip"], .037
    yield "bd_chin", "jaw", lm["jaw_chin"], .047


def add_face_support(body, face, evaluation):
    a, h = body.archetype, face.archetype
    ids = h.body_vertex_indices
    names, parents, seeds, radii = zip(*_supports(h))
    seeds = np.asarray(seeds)
    graph = adjacency(h.faces, h.num_vertices).tocsr()
    i, j = graph.nonzero()
    graph.data = np.linalg.norm(h.vertices[i] - h.vertices[j], axis=1).astype(float)
    dist = dijkstra(graph, indices=seeds, limit=max(radii)).T
    fields = np.maximum(1 - (dist / radii)**2, 0)**3
    # Use the same mirrored field even across asymmetrically triangulated quads.
    mirrors = body.archetype.joint_plan.mirrors
    for name in names:
        if name.endswith("_l"):
            peer = name[:-2] + "_r"
            mirrors[name], mirrors[peer] = peer, name
    peers = [names.index(mirrors.get(n, n)) for n in names]
    fields = .5 * (fields + fields[h.symmetry_vertex_map][:, peers])

    # Split only existing head/jaw influence. Identity transport stays on the
    # original skeleton, so following the surface cannot feed back into PCA.
    weights = np.zeros_like(fields, dtype=np.float32)
    for parent in ("head", "jaw"):
        cols = np.asarray(parents) == parent
        donor = a.default_skin_weights[ids, a.skeleton.joint_index(parent)]
        u = fields[:, cols]
        weights[:, cols] = (.75 * donor * h.attachment_weights)[:, None] * u / np.maximum(1, u.sum(1, keepdims=True))
    if np.any(weights[seeds, np.arange(len(names))] <= 0):
        raise ValueError("SMAL facial support has no skin influence at its anchor")

    for arch, samples, rows in ((a, body.samples + evaluation, ids), (h, face.samples, np.arange(len(ids)))):
        sk = arch.skeleton
        anchors = rows[seeds]
        parent_ids = [sk.joint_index(p) for p in parents]
        # SMAL rest rotations are identity. Positions on the crop are head-relative.
        delta = arch.vertices[anchors] - rest_positions(sk)[parent_ids]
        start = sk.num_joints
        sk.surface_joint_vertex_map.update(enumerate(anchors.tolist(), start))
        sk.joint_names.extend(names)
        sk.parent_indices.extend(parent_ids)
        sk.rest_local_translations = np.vstack([sk.rest_local_translations, delta])
        sk.rest_local_rotations_xyz = np.vstack([sk.rest_local_rotations_xyz, np.zeros_like(delta)])
        skin = arch.default_skin_weights
        identity = arch.identity_weights if arch.identity_weights is not None else skin
        arch.identity_weights = np.pad(identity, ((0, 0), (0, len(names))))
        arch.default_skin_weights = np.pad(skin, ((0, 0), (0, len(names))))
        arch.default_skin_weights[rows, start:] = weights
        for k, parent in enumerate(parent_ids):
            arch.default_skin_weights[rows, parent] -= weights[:, k]
        for sample in samples:
            sample.world_joints = np.vstack([sample.world_joints, sample.neutral_vertices[anchors]])
