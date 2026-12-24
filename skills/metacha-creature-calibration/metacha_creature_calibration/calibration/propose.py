"""Fit an editable skeleton and masks from visually identified surface landmarks."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..core.specs import JointPlan, PatchSpec, SkeletonSpec
from .checks import validate_plan
from .views import VIEWS, project


def pick(arch, views, point):
    name, x, y = point
    if name not in VIEWS:
        raise ValueError("Unknown view")
    with np.load(views / (name + ".npz")) as data:
        ids = data["face"]
        if not (0 <= y < ids.shape[0] and 0 <= x < ids.shape[1]) or ids[y, x] < 0:
            raise ValueError(f"Background pixel {point}")
        face = int(ids[y, x])
    vertices = arch.faces[face]
    tri = arch.vertices[vertices]
    xy = project(arch.vertices, VIEWS[name], arch.up_axis)(tri)[:, :2]
    weights = np.linalg.solve(np.vstack([xy.T, np.ones(3)]), [x, y, 1])
    return face, int(vertices[weights.argmax()]), weights @ tri


def generate(arch, views, annotations):
    """Only for unrigged meshes. Parent-first points are picked on opposing surfaces."""
    if arch.skeleton is not None:
        raise ValueError("Preserve existing rigs and edit their declarations directly")
    nodes = annotations["joints"]
    if nodes and nodes[0].get("parent") is not None:
        raise ValueError("First node must be the root")
    names, parents, centers, seeds, region_names = [], [], [], [], []
    plan = JointPlan()
    for node in nodes:
        parent = names.index(node["parent"]) if names else -1
        if len(node["points"]) < 2:
            raise ValueError("Each joint requires at least two surface points")
        picks = [pick(arch, views, p) for p in node["points"]]
        if len({p[1] for p in picks}) < 2:
            raise ValueError("Joint landmarks must span a cross section")
        centers.append(np.mean([p[2] for p in picks], axis=0))
        seeds.append([p[1] for p in picks])
        parents.append(parent)
        names.append(node["name"])
        region_names.append(node.get("region", node["name"]))
        if parent >= 0:
            plan.owners[names[-1]] = node.get("owner", region_names[parent])
        if "mirror" in node:
            plan.mirrors[names[-1]] = node["mirror"]
    if len(nodes) < 2:
        raise ValueError("At least two joints required")
    v, f = arch.vertices, arch.faces
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    graph = csr_matrix((lengths, e.T), shape=(len(v), len(v)))
    distances = np.stack([dijkstra(graph, directed=False, indices=ids, min_only=True) for ids in seeds], axis=1)
    if not np.isfinite(distances.min(1)).all():
        raise ValueError("Each disconnected mesh component needs visual seeds")
    centers = np.asarray(centers, np.float32)
    offsets = centers.copy()
    offsets[1:] -= centers[parents[1:]]
    width = np.median(np.linalg.norm(offsets[1:], axis=1))
    if (np.linalg.norm(offsets[1:], axis=1) <= 0).any():
        raise ValueError("Degenerate joint chain")
    sw = np.exp(-(distances-distances.min(1, keepdims=True)) / (width * .35))
    sw /= sw.sum(1, keepdims=True)
    arch.default_skin_weights = sw.astype(np.float32)
    arch.skeleton = SkeletonSpec(names, parents, offsets, np.zeros_like(offsets), list(range(len(nodes))))
    arch.joint_plan = plan
    arch.symmetry_mode = annotations.get("symmetry", "asymmetric")
    arch.character_type = "creature"
    arch.regions = []
    for region in dict.fromkeys(region_names):
        w = sw[:, np.array(region_names) == region].sum(1)
        ids = np.flatnonzero(w > 1e-6)
        arch.regions.append(PatchSpec(region, ids, w[ids].astype(np.float32),
                                     annotations.get("region_mirrors", {}).get(region)))
    validate_plan(arch)
    return arch
