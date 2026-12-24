"""Source-dependent measurements. Circumferences follow connected triangle cuts."""
import numpy as np

from typing import Dict, Optional
from ..core.specs import MeasurementContourSpec
from .checks import rest_positions
from .identity import ground_quadruped, identity_weights, symmetric


def _eval_contour_points_np(
    vertices: np.ndarray,
    spec: MeasurementContourSpec,
    v_map: Optional[Dict[int, int]] = None,
) -> Optional[np.ndarray]:
    """Fast NumPy barycentric edge_samples / vertex_indices point evaluator."""
    if spec.triangle_samples:
        ids, weights = zip(*spec.triangle_samples)
        if v_map is not None:
            ids = [[v_map[i] for i in face] for face in ids]
        return np.einsum("ij,ijc->ic", np.asarray(weights, dtype=vertices.dtype), vertices[list(ids)])
    if spec.edge_samples:
        if v_map is not None:
            va = [v_map[s[0]] for s in spec.edge_samples]
            vb = [v_map[s[1]] for s in spec.edge_samples]
        else:
            va = [s[0] for s in spec.edge_samples]
            vb = [s[1] for s in spec.edge_samples]
        alpha = np.asarray([s[2] for s in spec.edge_samples], dtype=vertices.dtype)[:, None]
        return alpha * vertices[va] + (1.0 - alpha) * vertices[vb]
    if spec.vertex_indices:
        idx = [v_map[vi] for vi in spec.vertex_indices] if v_map is not None else spec.vertex_indices
        return vertices[idx]
    return None


def compute_measurement_np(
    vertices: np.ndarray,
    spec: MeasurementContourSpec,
    raw_controls: Optional[np.ndarray] = None,
) -> float:
    """Fast NumPy evaluation for all 5 UE 5.9 BodyMeasurement kinds."""
    kind = spec.kind.lower()
    if kind in ("height", "axis"):
        ax = spec.axis
        if len(spec.vertex_indices) >= 2:
            v_lo, v_hi = spec.vertex_indices[0], spec.vertex_indices[1]
            return float(vertices[v_hi, ax] - vertices[v_lo, ax])
        return float(vertices[:, ax].max() - vertices[:, ax].min())
    if kind in ("distance", "indexed_line", "sampled_line"):
        pts = _eval_contour_points_np(vertices, spec)
        if pts is None or len(pts) < 2:
            return 0.0
        return float(np.linalg.norm(pts[1:] - pts[:-1], axis=1).sum())
    if kind == "circumference":
        pts = _eval_contour_points_np(vertices, spec)
        if pts is None or len(pts) < 3:
            return 0.0
        nxt = np.roll(pts, -1, axis=0)
        return float(np.linalg.norm(nxt - pts, axis=1).sum())
    if kind == "semantic":
        if raw_controls is None or not spec.semantic_weights:
            return float(spec.semantic_bias)
        w = np.asarray(spec.semantic_weights, dtype=np.float32)
        n = min(w.size, raw_controls.size)
        return float(spec.semantic_bias + float(np.dot(raw_controls[:n], w[:n])))
    raise ValueError(f"Unknown measurement kind: {spec.kind}")


def plane_loop(v, f, origin, normal):
    """Trace the closed component nearest the anatomical centre and retain edge coordinates."""
    d = (v.astype(float) - origin) @ normal
    d[d == 0] = 1e-10
    pos = d[f] > 0
    hit = f[pos.any(1) & ~pos.all(1)]
    edges = {}
    for a, b, c in hit:
        p, q = [tuple(sorted((int(i), int(j)))) for i, j in ((a, b), (b, c), (c, a)) if d[i]*d[j] < 0]
        edges.setdefault(p, []).append(q)
        edges.setdefault(q, []).append(p)
    candidates = []
    while edges:
        start = next(iter(edges))
        loop = []
        current = start
        while current in edges:
            loop.append(current)
            ns = edges.pop(current)
            current = next((x for x in ns if x in edges), None)
        if start not in ns or len(loop) < 6:
            continue
        a, b = np.array(loop).T
        alpha = d[b] / (d[b] - d[a])
        points = v[b] + alpha[:, None] * (v[a] - v[b])
        samples = [(i, j, float(x)) for (i, j), x in zip(loop, alpha)]
        candidates.append((np.linalg.norm(points.mean(0) - origin), samples))
    if not candidates:
        raise ValueError(f"No closed measurement loop near {origin}")
    return min(candidates, key=lambda x: x[0])[1]


def _human(arch, j):
    v, f = arch.vertices, arch.faces
    contours = {m.name: m for m in arch.measurements}
    for key, y in {"Hip": .51, "High Hip": .555, "Waist": .62, "Chest": .739,
                   "Underbust": .703, "Neck Base": .850, "Neck": .862}.items():
        m = contours[key]
        m.vertex_indices = []
        m.edge_samples = plane_loop(v, f, [0, y * v[:, 1].max(), .03], [0, 1, 0])
    for key, a, b, t in [
        ("Bicep", "upperarm01.L", "lowerarm01.L", .51),
        ("Forearm", "lowerarm01.L", "wrist.L", .38),
        ("Wrist", "lowerarm01.L", "wrist.L", .93),
        ("Hand Circumference", "wrist.L", "finger3-1.L", .80),
        ("Thigh", "upperleg01.L", "lowerleg01.L", .41),
        ("Knee", "upperleg01.L", "lowerleg01.L", 1.),
        ("Calf", "lowerleg01.L", "foot.L", .36),
    ]:
        m = contours[key]
        m.vertex_indices = []
        axis = j[b] - j[a]
        m.edge_samples = plane_loop(v, f, j[a] + t * axis, axis)
    return list(contours.values())


def _animal(arch, j):
    v, f = arch.vertices, arch.faces
    specs = []
    def line(name, group, stage, fields, points, kind="distance"):
        ids = [int(np.linalg.norm(v - pt, axis=1).argmin()) for pt in points]
        specs.append(MeasurementContourSpec(name, kind, ids, solve_stage=stage,
                                            solve_regions=fields, category=group))

    def ring(name, group, stage, fields, origin, normal):
        samples = plane_loop(v, f, origin, normal)
        specs.append(MeasurementContourSpec(name, "circumference", edge_samples=samples, solve_stage=stage,
                                            solve_regions=fields, category=group))

    line("Withers Height", "Global", 0, ["global"],
         [v[v[:, 1].argmin()], j["withers"] + [0, .17, .10]], "axis")
    line("Trunk Length", "Trunk", 1, ["joint_pelvis", "joint_abdomen", "joint_chest"],
         [j["pelvis"] + [0, .11, 0], j["withers"] + [0, .16, .11]])
    for n, r, z in [("Chest Girth", "chest", .105), ("Belly Girth", "abdomen", -.155),
                    ("Croup Girth", "pelvis", -.32)]:
        fields = ([r, "hind_upper_l", "hind_upper_r", "abdomen", "joint_pelvis",
                   "joint_abdomen", "joint_hind_upper_l", "joint_hind_upper_r"] if r == "pelvis" else [r])
        ring(n, "Trunk", 1, fields, [0, .69, z], [0, 0, 1])
    for group, stage, prefix, bones in [
        ("Forelegs", 2, "fore", ["shoulder", "elbow", "carpus", "front_paw"]),
        ("Hindlegs", 3, "hind", ["hip", "stifle", "hock", "hind_paw"]),
    ]:
        for k, segment in enumerate(["upper", "lower", "pastern"]):
            fields = [f"{prefix}_{segment}_{side}" for side in "lr"]
            a, b = [j[bone + "_l"] for bone in bones[k:k+2]]
            label = prefix.title() + " " + segment.title()
            line(label + " Length", group, stage, ["joint_" + r for r in fields], [a, b])
            if k == 0:
                # The upper limbs are continuous with the trunk at this level.
                lateral = a + .54 * (b - a) + [.12, 0, 0]
                line("Shoulder Width" if stage == 2 else "Hip Width", group, stage,
                     fields + (["chest", "joint_chest"] if stage == 2 else ["pelvis", "joint_pelvis"]),
                     [lateral, lateral * [-1, 1, 1]])
            else:
                ring(label + " Girth", group, stage, fields, a + .54 * (b - a), b - a)
        paw = bones[-1]
        c = j[paw + "_l"]
        line(paw.replace("_", " ").title() + " Width", group, stage,
             [paw + "_" + side for side in "lr"], [c + [-.055, -.03, .04], c + [.055, -.03, .04]])
    line("Neck Length", "Head & tail", 4, ["joint_neck"], [j["withers"], j["neck"], j["head"]])
    ring("Neck Girth", "Head & tail", 4, ["neck"], (j["neck"] + j["head"])/2, [0, 0, 1])
    line("Head Width", "Head & tail", 4, ["head", "neck"], [j["head"] + [x, 0, .07] for x in (-.14, .14)])
    line("Tail Length", "Head & tail", 5, ["joint_tail", "tail"],
         [j[f"tail_{i}"] + [0, .025, 0] for i in range(1, 8)] + [v[v[:, 2].argmin()]])
    return specs


def calibrate_measurements(dataset, evaluation, info):
    arch = dataset.archetype
    j = dict(zip(arch.skeleton.joint_names, rest_positions(arch.skeleton)))
    animal = arch.character_type == "creature"
    arch.measurements = (_animal if animal else _human)(arch, j)
    arch.scale_measurement = "Withers Height" if animal else "Height"
    shafts = ({f"{end}_{part}_{side}" for end in ("fore", "hind")
               for part in ("upper", "lower", "pastern") for side in "lr"} if animal else
              {r for r, limit in arch.joint_plan.limits.items() if limit == 1})
    arch.identity_weights = identity_weights(arch, .038 if animal else .019, shafts)
    height = next(m for m in arch.measurements if m.name == arch.scale_measurement)
    rows = dataset.samples + evaluation
    names = arch.skeleton.joint_names
    mirror = [names.index(arch.joint_plan.mirrors.get(n, n)) for n in names]
    if animal:
        from .smal import tail_weights
        tail_weights(arch)
        owners = arch.default_skin_weights.argmax(1)
        front, rear = [np.flatnonzero(owners == names.index(n)) for n in ("front_paw_l", "hind_paw_l")]
        for row in rows:
            ground_quadruped(row, front, rear)
    sizes = np.array([compute_measurement_np(s.neutral_vertices, height) for s in rows])
    train_sizes = sizes[:len(dataset.samples)]
    reference = float(train_sizes.mean())
    info.update(reference_size=reference, scale_measurement=height.name)
    for row, size in zip(rows, sizes):
        scale = float(size / reference)
        info["registrations"][row.sample_id]["scale"] = scale
        row.world_joints = symmetric(row.world_joints, mirror)
        shift = (j[names[0]] - row.world_joints[0] / scale) * [1, 0, 1]
        for xyz in (row.neutral_vertices, row.world_joints):
            xyz /= scale
            xyz += shift
    for spec in arch.measurements:
        if spec.kind == "semantic":
            continue
        values = train_sizes if spec is height else [compute_measurement_np(row.neutral_vertices, spec) for row in dataset.samples]
        lo, hi = np.quantile(values, [.05, .95])
        if not 0 < lo < hi:
            raise ValueError(f"Invalid range for {spec.name}: {lo}, {hi}")
        spec.min_value, spec.max_value = float(lo), float(hi)
