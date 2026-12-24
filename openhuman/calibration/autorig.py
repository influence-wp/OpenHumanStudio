"""Mesh-only rig candidates. Coordinates stay in the source mesh frame."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from ..core.specs import JointPlan, PatchSpec, SkeletonSpec
from .checks import rest_positions, validate_plan


def _layout(arch, profile):
    # Canonical X=lateral, Y=up, Z=depth. Sample the target, never a reference mesh.
    axes = [0, 1, 2] if arch.up_axis == "Y" else [0, 2, 1]
    v = arch.vertices[:, axes].astype(float)
    if arch.up_axis == "Z":
        v[:, 2] *= -1
    span = np.ptp(v, axis=0)
    origin = (v.min(0) + v.max(0)) / 2
    origin[1] = v[:, 1].min()
    h = span[1]
    if min(span) <= 0:
        raise ValueError("Expected a 3D rest mesh")
    x, y, _ = ((v-origin)/h).T
    shin = x[np.abs(y-.25) < .035]
    bilateral = (len(shin) > 0 and shin.min() < -.03 and shin.max() > .03
                 and np.min(abs(shin)) > .008 and span[0] > .56*h
                 and all(np.any((side*x > .26) & (y > .45)) for side in (-1, 1)))
    if profile == "auto":
        if bilateral:
            profile = "humanoid"
        elif max(span) > 2*np.sort(span)[-2]:
            profile = "chain"
        else:
            raise ValueError("Ambiguous anatomy. Use multi-view annotations or specify a profile")
    names, parents, centers = [], [], []

    def add(name, parent, point):
        parents.append(names.index(parent) if parent else -1)
        names.append(name)
        centers.append(point)

    def section(u, level, mask):
        ids = np.flatnonzero(mask)
        if len(ids) < 4:
            raise ValueError("Insufficient cross-section evidence. Use visual annotations")
        dist = abs(u[ids]-level)
        band = v[ids[dist <= max(.009, np.partition(dist, 3)[3])]]
        return .5*(band.min(0)+band.max(0))

    if profile == "chain":
        axis = span.argmax()
        u = (v[:, axis]-v[:, axis].min())/span[axis]
        for i, t in enumerate(np.linspace(.07, .93, 6)):
            p = section(u, t, u >= 0)
            p[axis] = v[:, axis].min()+t*span[axis]
            add(f"segment_{i}", names[-1] if names else None, p)
    else:
        for name, t in zip(("pelvis", "spine", "chest", "neck", "head"), (.535, .65, .785, .865, .935)):
            p = section(y, t, abs(x) < .09)
            p[:2] = origin[:2]+[0, t*h]
            add(name, names[-1] if names else None, p)
        for side, sign in (("l_", 1), ("r_", -1)):
            lateral = sign*x
            for name, parent, t in (("thigh", "pelvis", .52), ("knee", side+"thigh", .285),
                                     ("ankle", side+"knee", .057)):
                p = section(y, t, lateral > .005)
                if name == "thigh":
                    p[0] = section(y, .425, lateral > .005)[0]
                add(side+name, parent, p)
            foot = v[(y < .055) & (lateral > 0)]
            if not len(foot):
                raise ValueError("Missing foot")
            add(side+"toe", side+"ankle", foot[foot[:, 2].argmax()]*.8 + p*.2)
            reach = lateral[y > .42].max()
            for name, parent, t in (("shoulder", "chest", .29), ("elbow", side+"shoulder", .58),
                                     ("wrist", side+"elbow", .81), ("hand", side+"wrist", .95)):
                p = section(lateral, reach*t, y > .43)
                if name == "shoulder":
                    p[1] = origin[1]+.80*h
                    p[2] = centers[2][2]
                add(side+name, parent, p)
    centers = np.asarray(centers, np.float32)
    if arch.up_axis == "Z":
        centers[:, 2] *= -1
    return profile, names, parents, centers[:, axes]


def _weights(v, f, centers, parents):
    # Segment influence belongs to the proximal joint. Trim both ends to avoid
    # coincident distance minima at a branching point.
    dist = np.full((len(v), len(centers)), np.inf)
    for j, parent in enumerate(parents):
        if j not in parents:
            dist[:, j] = np.linalg.norm(v-centers[j], axis=1)
        if j:
            a = centers[parent]
            d = centers[j]-a
            if d@d <= 1e-14:
                raise ValueError("Zero length segment")
            t = np.clip((v-a)@d/(d@d), .12, .88)
            err = np.linalg.norm(v-a-t[:, None]*d, axis=1)
            dist[:, parent] = np.minimum(dist[:, parent], err)
    scale = np.ptp(v, axis=0).max()
    width = np.maximum(.012*scale, .42*dist.min(1))
    seeds = np.exp(-(dist**2-dist.min(1, keepdims=True)**2)/width[:, None]**2)
    seeds /= seeds.sum(1, keepdims=True)
    return diffuse(v, f, seeds, .021, 4)


def diffuse(v, f, seeds, width, steps):
    scale = np.ptp(v, axis=0).max()
    edges = np.unique(np.sort(np.vstack((f[:, :2], f[:, 1:], f[:, [2, 0]])), axis=1), axis=0)
    i, j = edges.T
    lengths = np.linalg.norm(v[i]-v[j], axis=1)
    if (lengths == 0).any():
        raise ValueError("Zero length mesh edge")
    # Screened graph Laplacian. Diffusion only follows mesh edges.
    a = csr_matrix(((width*scale/lengths)**2, (i, j)), shape=(len(v), len(v)))
    a = a+a.T
    degree = a.sum(axis=1).A1
    solve = splu((diags(1+degree/6)-a/6).tocsc()).solve
    w = seeds
    for _ in range(steps):
        w = solve(w)
    w[w < 1e-5] = 0
    return w/w.sum(1, keepdims=True)


def bind(arch, profile="auto", *, visual=False, reference=None):
    if visual:
        s = arch.skeleton
        names, parents, centers = s.joint_names.copy(), s.parent_indices.copy(), rest_positions(s)
        plan = arch.joint_plan
        profile = "visual"
    else:
        if arch.skeleton is not None:
            raise ValueError("Preserve the existing skeleton")
        profile, names, parents, centers = _layout(arch, profile)
        if profile == "humanoid":
            import torch
            from .reference_bind import bind_humanoid
            from .fit_skin import refine
            # Registration accumulates many surface displacements at the same
            # vertex. Fix CPU reduction order before fitting the skin.
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                bind_humanoid(arch, names, centers, reference)
            finally:
                torch.set_num_threads(threads)
            validate_plan(arch)
            refine(arch)
            return "metahuman"
        plan = JointPlan()
    n = len(names)
    sw = _weights(arch.vertices, arch.faces, centers, parents)
    if not visual:
        arch.regions = []
        for j, name in enumerate(names):
            ids = np.flatnonzero(sw[:, j])
            arch.regions.append(PatchSpec(name, ids, sw[ids, j].astype(np.float32)))
            if j:
                plan.owners[name] = names[parents[j]]
                if parents.count(parents[j]) == 1:
                    plan.limits[names[parents[j]]] = 1
        arch.character_type = "creature"
        arch.symmetry_mode = "asymmetric"
    offsets = centers.copy()
    offsets[1:] -= centers[parents[1:]]
    # Bind each passive helper on its driver's outgoing segment. Its rest offset
    # tracks length edits through the same follower map used by the trainer.
    pivots = [j for j in range(1, n) if j in parents]
    if not pivots:
        raise ValueError("Need at least one articulated segment")
    ends = [parents.index(j) for j in pivots]
    local = .18*offsets[ends]
    w = np.pad(sw, ((0, 0), (0, len(pivots))))
    for k, j in enumerate(pivots):
        helper = "bd_"+names[j]+"_bend"
        plan.followers[helper] = names[ends[k]]
        names.append(helper)
        parents.append(j)
        # A smooth patch near the articulation, restricted to this segment's
        # surface support so a nearby limb cannot attract the helper.
        distance = np.linalg.norm(arch.vertices-(centers[j]+local[k]), axis=1)
        radius = max(.25*np.linalg.norm(offsets[ends[k]]), distance.min())
        influence = .5*np.exp(-.5*(distance/radius)**2)
        w[:, n+k] = sw[:, j]*influence
        w[:, j] = sw[:, j]*(1-influence)
    w[w < 1e-5] = 0
    if w.shape[1] > 8:
        np.put_along_axis(w, np.argpartition(-w, 8, axis=1)[:, 8:], 0, axis=1)
    arch.default_skin_weights = (w/w.sum(1, keepdims=True)).astype(np.float32)
    lt = np.vstack([offsets, local])
    arch.skeleton = SkeletonSpec(names, parents, lt, np.zeros_like(lt), list(range(n)),
                                 dependent_joint_indices=list(range(n, len(names))))
    arch.joint_plan = plan
    validate_plan(arch)
    return profile
