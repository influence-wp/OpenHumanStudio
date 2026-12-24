"""Offline binding probes. No pose driver is attached to the body model."""
import numpy as np
import torch
from PIL import Image, ImageDraw

from ..core.skinning import compute_bind_matrices, forward_kinematics, lbs
from .geometry import crossings
from .views import SIZE, VIEWS, project, raster


def _normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def _preview(v, f, center, extent, up, label, bad):
    local = np.linalg.norm(v-center, axis=1) < extent
    ids = np.flatnonzero(local[f].any(1))
    panel = Image.new("RGB", (SIZE*3, SIZE))
    for col, view in enumerate(("front", "left" if center[0] >= v[:, 0].mean() else "right", "oblique")):
        q = project(v[local], VIEWS[view], up)(v)
        faces, _ = raster(q, f[ids])
        n = _normals(v, f[ids])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        rgb = (.35+.65*abs(n @ [-.3, -.4, .86]))[:, None]*[210, 220, 240]
        rgb[np.isin(ids, bad)] = [255, 58, 72]
        pixels = rgb[faces].astype(np.uint8)
        if col == 2:
            wire = (faces != np.roll(faces, 1, 0)) | (faces != np.roll(faces, 1, 1))
            pixels[wire] = (pixels[wire]*.50).astype(np.uint8)
        pixels[faces < 0] = [18, 24, 36]
        panel.paste(Image.fromarray(pixels), (col*SIZE, 0))
    ImageDraw.Draw(panel).text((8, 8), label, fill="white")
    return panel.resize((672, 224), Image.Resampling.LANCZOS)


def _generic_probes(s):
    for j in s.core_joint_indices:
        children = [k for k in s.core_joint_indices if s.parent_indices[k] == j]
        if not j or not children:
            continue
        axis = (int(np.argmax(abs(s.rest_local_translations[children[0]])))+1)%3
        for angle in (-35, 35):
            delta = torch.zeros(s.num_joints, 3)
            delta[j, axis] = np.deg2rad(angle).item()
            yield s.joint_names[j], j, f"{angle} deg", delta


def audit(arch, output=None):
    s, v, f = arch.skeleton, arch.vertices, arch.faces
    w = arch.default_skin_weights
    if (not np.isfinite(w).all() or w.min() < 0 or not np.allclose(w.sum(1), 1, atol=1e-6)
            or (w > 0).sum(1).max() > 8):
        raise ValueError("Invalid skin influences")
    t = torch.from_numpy(s.rest_local_translations)
    r = torch.from_numpy(s.rest_local_rotations_xyz)
    bind, inv = compute_bind_matrices(t, r, s.parent_indices)
    skin, points = torch.from_numpy(w), torch.from_numpy(v)
    scale = float(np.ptp(v, axis=0).max())
    error = float((lbs(points, skin, bind, inv)-points).abs().max())/scale
    n = _normals(v, f)
    area = np.linalg.norm(n, axis=1)
    baseline = {tuple(sorted(pair)) for pair in crossings(v, f)}
    poses, panels = [], []
    core = s.core_joint_indices
    helpers = s.dependent_joint_indices+list(s.surface_joint_vertex_map)
    parents = [s.parent_indices[j] for j in helpers]
    rest_local = inv[parents] @ bind[helpers]
    drift = 0.
    reference = "bd_breast_body_l" in s.joint_names and "upperarm_l" in s.joint_names
    if reference:
        from .pose_sweep import samples
        probes = samples(arch)
    else:
        probes = _generic_probes(s)
    worst = {}
    for group, j, label, delta in probes:
        name = s.joint_names[j]
        world = forward_kinematics(t, r, s.parent_indices, pose_rotations_xyz=delta)
        if helpers:
            inherited = world[parents] @ rest_local
            drift = max(drift, float((world[helpers]-inherited).abs().max()))
        q = lbs(points, skin, world, inv).numpy()
        # Compare normals in the transported frame, not against the fixed rest pose.
        rotation = (world @ inv)[:, :3, :3].numpy()
        transform = (w@rotation.reshape(s.num_joints, 9))[f].mean(1)
        expected = np.einsum("fij,fj->fi", transform.reshape(-1, 3, 3), n)
        nq = _normals(q, f)
        ratio = np.linalg.norm(nq, axis=1)/np.maximum(area, 1e-20)
        bad = np.flatnonzero(((expected*nq).sum(1) <= 0) | (ratio < .2) | (ratio > 4))
        pairs = sorted({tuple(sorted(pair)) for pair in crossings(q, f)}-baseline)
        # Keep all observed hits. Distinguish contacts between distant rest
        # surfaces from folds near a single joint, without changing the gate.
        separated = 0
        if pairs:
            a, b = v[f[np.asarray(pairs)]].mean(2).transpose(1, 0, 2)
            separated = int((np.linalg.norm(a-b, axis=1) > .05*scale).sum())
        displacement = float(np.linalg.norm(q-v, axis=1).max())/scale
        active = displacement < 1e-5 if group == "return" else displacement > 1e-5
        controls = {s.joint_names[k]: np.rad2deg(delta[k].numpy()).tolist()
                    for k in np.flatnonzero(delta.abs().sum(1).numpy())}
        poses.append(dict(group=group, joint=name, label=label, local_degrees=controls, active=active,
                          distorted=bad.tolist(), new_pairs=pairs, distant_pairs=separated,
                          min_area_ratio=float(ratio.min()),
                          max_area_ratio=float(ratio.max()), displacement=displacement))
        score = len(bad)+len(pairs)
        if output and (group not in worst or score > worst[group][0]):
            worst[group] = (score, q, world[j, :3, 3].numpy(), name+" "+label, np.union1d(bad, np.ravel(pairs)))
    for _, q, center, label, bad in worst.values():
        panels.append(_preview(q, f, center, .115*scale, arch.up_axis, label, bad))
    if panels:
        sheet = Image.new("RGB", (1344, 224*((len(panels)+1)//2)))
        for i, panel in enumerate(panels):
            sheet.paste(panel, (672*(i%2), 224*(i//2)))
        sheet.save(output / "poses.png")
    # A structural joint may carry only its descendants, e.g. the root or upper arm.
    unused = [s.joint_names[j] for j in core+helpers if w[:, j].max() < 1e-5
              and (j in helpers or j not in s.parent_indices)]
    coverage = {s.joint_names[j]: dict(parent=s.joint_names[s.parent_indices[j]],
                peak=float(w[:, j].max()), vertices=int(np.count_nonzero(w[:, j]))) for j in helpers}
    leak = 0.
    if arch.character_type == "humanoid":
        x = v[:, 0]-float(t[0, 0])
        for sign, prefix in ((1, "l_"), (-1, "r_")):
            cols = [name.endswith("_"+prefix[0]) for name in s.joint_names]
            leak = max(leak, float(w[sign*x < -.04*scale][:, cols].sum(1).max(initial=0)))
    failed_poses = sum(bool(p["distorted"] or p["new_pairs"] or not p["active"]) for p in poses)
    failed = not poses or not helpers or unused or drift > 1e-5 or error > 1e-5 or leak > .01 or failed_poses
    return dict(status="FAIL" if failed else "REVIEW", rest_error=error, helpers=coverage,
                inheritance_error=drift, unused=unused,
                opposite_side_peak=leak if arch.character_type == "humanoid" else None,
                pose_count=len(poses), failed_poses=failed_poses,
                max_influences=int((w > 0).sum(1).max()), rest_pairs=len(baseline), poses=poses)
