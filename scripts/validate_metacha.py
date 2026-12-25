"""Check neutral reconstructions and every exposed edit limit on a reviewed pair."""
import argparse
import json
from pathlib import Path

import numpy as np

from openhuman.calibration.controls import reversed_on_mirror
from openhuman.calibration.checks import fingerprint
from openhuman.calibration.identity import normals
from openhuman.calibration.workflow import require_pair, write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.rigger.neutral import NeutralEditor
from openhuman.trainer.paired import reconstructed
from scripts.train_metacha import load_pair


def anchor_error_mm(skeleton, result):
    anchors = skeleton.surface_joint_vertex_map
    if not anchors:
        return 0.
    joints, vertices = np.asarray(list(anchors.items())).T
    delta = result["world_joints"][joints] - result["vertices"][vertices]
    return float(np.linalg.norm(delta, axis=1).max() * 1000)


def check_limits(editor):
    a, h = editor.body.archetype, editor.face.archetype
    outside = np.ones(a.num_vertices, dtype=bool)
    outside[h.body_vertex_indices[h.attachment_weights > 0]] = False
    for preset, limits in editor.limits.items():
        baseline = editor.baselines[preset]["vertices"]
        paired = set()
        for key, bounds in limits.items():
            peer = editor.peer(key)
            # Exercise each side independently and each mirrored pair once.
            symmetry = [False, True] if peer and key not in paired else [False]
            if not peer:
                symmetry = [not reversed_on_mirror(key)]
            paired.add(peer)
            center = editor.center(preset, key)
            for linked in symmetry:
                for side, value in enumerate(bounds):
                    if abs(value - center) < 1e-8:
                        continue
                    values = {key: value}
                    result = editor.evaluate(preset, values, linked)
                    quality = editor.quality(preset, result, values)
                    displacement = np.linalg.norm(result["vertices"] - baseline, axis=1) * 1000
                    leak = float(displacement[outside].max(initial=0)) if key.startswith(("face/", "landmark/")) else 0.
                    drift = anchor_error_mm(a.skeleton, result)
                    yield dict(preset=preset, key=key, symmetric=linked, side=side, value=value,
                               center=center, mm=float(displacement.max()), leak=leak, anchor_mm=drift,
                               ok=bool(editor.valid(quality) and max(leak, drift) <= .001), **quality)


def check_identities(editor, dataset, split):
    a, h = editor.body.archetype, editor.face.archetype
    sk = a.skeleton
    mapping = editor.body.joint_estimator.joint_joint_matrix
    dependent = [i for i in sk.dependent_joint_indices if "_null" not in sk.joint_names[i]
                 and np.any(np.delete(mapping[:, i], i))]
    followers = mapping[:, dependent].T
    offsets = editor.body.follower_offsets[dependent]
    head = h.body_vertex_indices
    for sample, result, fit in reconstructed(editor, dataset):
        v = sample.neutral_vertices
        u = result["vertices"]
        diff = (u - v).astype(float) * 1000
        flips = int(((normals(v, a.faces) * normals(u, a.faces)).sum(1) <= 0).sum())
        crossings = int(editor.count_crossings(u))
        drift = anchor_error_mm(a.skeleton, result)
        j = result["world_joints"]
        joint = np.linalg.norm(j - sample.world_joints, axis=1)*1000
        roles = {}
        for name, group in (("core", sk.core_joint_indices), ("dependent", sk.dependent_joint_indices),
                            ("surface", list(sk.surface_joint_vertex_map))):
            if group:
                errors = joint[group]
                roles[name] = dict(rms_mm=float(np.sqrt(np.mean(errors**2))), max_mm=float(errors.max()),
                                   worst=sk.joint_names[group[errors.argmax()]])
        # Separate the supplied helper positions from the constraint the decoder actually enforces.
        source = sample.world_joints
        source_gap = np.linalg.norm(followers @ source - source[dependent], axis=1)
        follow_gap = np.linalg.norm(followers @ j + offsets*result["scale"] - j[dependent], axis=1)
        projected = np.linalg.norm(followers @ source + offsets - source[dependent], axis=1)
        follow_mm = float(1000*follow_gap.max(initial=0))
        outside = max(0., float(editor.distance(u, j)[editor.inside].max())) if editor.inside else 0.
        yield dict(split=split, id=sample.sample_id, outside_mm=outside, contact_vertices=fit["contact_vertices"],
                   roles=roles, source_offset_gap_mm=float(1000*projected.max(initial=0)),
                   source_follower_gap_mm=float(1000*source_gap.max(initial=0)), dependent_mm=follow_mm,
                   joint_rms_mm=float(np.sqrt(np.mean(joint**2))), joint_max_mm=float(joint.max()),
                   body_mm=float(np.sqrt(np.mean(diff**2))),
                   head_mm=float(np.sqrt(np.mean(diff[head]**2))), reversed=flips, crossings=crossings,
                   anchor_mm=drift, ok=not (flips or crossings or max(drift, follow_mm, outside) > .001))


def reviewed_pair(root):
    data = root / "dataset"
    body, face = load_pair(data)
    reg = data / "registration.json"
    require_pair(body, face, root / "calibration", json.loads(reg.read_text(encoding="utf-8-sig")) if reg.exists() else {})
    editor = NeutralEditor(root / "models")
    for source, model in ((body.archetype, editor.body.archetype), (face.archetype, editor.face.archetype)):
        if fingerprint(source.skeleton, source.default_skin_weights, source.regions, source.landmarks) != fingerprint(
                model.skeleton, model.default_skin_weights, model.regions, model.landmarks):
            raise ValueError(f"Model does not match the reviewed {source.domain} rig and regions")
    return editor, body


def validate(root, identities_only=False):
    editor, body = reviewed_pair(root)
    data = root / "dataset"
    out = root / "qa"
    out.mkdir(exist_ok=True)
    identities = list(check_identities(editor, body, "body"))
    if (data / "validation").exists():
        holdout = CustomFolderLoader.load_body(data / "validation")
        identities.extend(check_identities(editor, holdout, "validation"))
    write_json(out / "identities.json", identities)
    print(root.name, len(identities), "identities", flush=True)
    if identities_only:
        return sum(not item["ok"] for item in identities)
    limits = list(check_limits(editor))
    write_json(out / "endpoints.json", limits)
    failed = sum(not item["ok"] for item in identities + limits)
    print(root.name, len(limits), "endpoints,", failed, "failures", out)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path, help="e.g. outputs/metacha/smal")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--identities-only", action="store_true")
    mode.add_argument("--controls-only", action="store_true", help="Check the deployed controls without a training dataset")
    args = parser.parse_args()
    if args.controls_only:
        root = args.profile_dir
        rows = list(check_limits(NeutralEditor(root / "models")))
        (root / "qa").mkdir(exist_ok=True)
        write_json(root / "qa/studio-endpoints.json", rows)
        failed = sum(not r["ok"] for r in rows)
        print(root.name, len(rows), "endpoints,", failed, "failures")
        raise SystemExit(int(failed > 0 or not rows))
    raise SystemExit(int(validate(args.profile_dir, args.identities_only) > 0))
