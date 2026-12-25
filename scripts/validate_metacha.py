"""Check neutral reconstructions and every exposed edit limit on a reviewed pair."""
import argparse
import json
from pathlib import Path

import numpy as np

from openhuman.calibration.checks import fingerprint
from openhuman.calibration.identity import normals
from openhuman.calibration.workflow import require_pair, write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.rigger.neutral import NeutralEditor
from openhuman.trainer.paired import project_body, project_head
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
                symmetry = [not key.endswith("/x")]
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
                    leak = float(displacement[outside].max(initial=0)) if key.startswith("face/") else 0.
                    drift = anchor_error_mm(a.skeleton, result)
                    yield dict(preset=preset, key=key, symmetric=linked, side=side, value=value,
                               center=center, mm=float(displacement.max()), leak=leak, anchor_mm=drift,
                               ok=bool(editor.valid(quality) and max(leak, drift) <= .001), **quality)


def check_identities(editor, dataset, split):
    a, h = editor.body.archetype, editor.face.archetype
    head = h.body_vertex_indices
    for sample, coeffs in zip(dataset.samples, project_body(editor.body, dataset.neutral_vertices_array())):
        v = sample.neutral_vertices
        editor.presets["_reconstruction"] = dict(
            scale=1., global_coeffs=coeffs, head=project_head(editor.face, a, v, sample.world_joints))
        result = editor.evaluate("_reconstruction", {})
        u = result["vertices"]
        diff = (u - v).astype(float) * 1000
        flips = int(((normals(v, a.faces) * normals(u, a.faces)).sum(1) <= 0).sum())
        crossings = int(editor.count_crossings(u))
        drift = anchor_error_mm(a.skeleton, result)
        yield dict(split=split, id=sample.sample_id, body_mm=float(np.sqrt(np.mean(diff**2))),
                   head_mm=float(np.sqrt(np.mean(diff[head]**2))), reversed=flips, crossings=crossings,
                   anchor_mm=drift, ok=not (flips or crossings or drift > .001))
    editor.presets.pop("_reconstruction", None)


def validate(root):
    data = root / "dataset"
    body, face = load_pair(data)
    reg = data / "registration.json"
    require_pair(body, face, root / "calibration", json.loads(reg.read_text(encoding="utf-8-sig")) if reg.exists() else {})
    editor = NeutralEditor(root / "models")
    for source, model in ((body.archetype, editor.body.archetype), (face.archetype, editor.face.archetype)):
        if fingerprint(source.skeleton, source.default_skin_weights, source.regions) != fingerprint(
                model.skeleton, model.default_skin_weights, model.regions):
            raise ValueError(f"Model does not match the reviewed {source.domain} rig and regions")
    out = root / "qa"
    out.mkdir(exist_ok=True)
    identities = list(check_identities(editor, body, "body"))
    if (data / "validation").exists():
        holdout = CustomFolderLoader.load_body(data / "validation")
        identities.extend(check_identities(editor, holdout, "validation"))
    write_json(out / "identities.json", identities)
    print(root.name, len(identities), "identities", flush=True)
    limits = list(check_limits(editor))
    write_json(out / "endpoints.json", limits)
    failed = sum(not item["ok"] for item in identities + limits)
    print(root.name, len(limits), "endpoints,", failed, "failures", out)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path, help="e.g. outputs/metacha/smal")
    raise SystemExit(int(validate(parser.parse_args().profile_dir) > 0))
