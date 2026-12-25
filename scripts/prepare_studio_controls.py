"""Attach reviewed face picks and additive controls to an existing, unchanged trained model."""
import argparse
import json
from pathlib import Path

import numpy as np

from openhuman.calibration.controls import calibrated_intervals
from openhuman.calibration.workflow import require_pair, write_json
from openhuman.rigger.neutral import NeutralEditor, control_signature, marker_surface
from scripts.train_metacha import load_pair


def transferable_markers(target, source):
    if marker_surface(target) != marker_surface(source):
        raise ValueError("Head surfaces, attachment or regions differ. Calibrate this target directly.")
    points = {k: v for k, v in source.landmarks.items() if k.startswith(("handle.", "detail."))}
    if not points:
        raise ValueError("Review the region handles and detail landmarks first")
    return points


def previous_limits(editor, rows):
    result = {p: {} for p in editor.presets}
    for row in rows:
        p, key = row["preset"], row["key"]
        if not row["ok"] or key not in editor.limits[p] or abs(row["center"] - editor.center(p, key)) > 1.e-5:
            raise ValueError(f"Endpoint baseline does not match {p} {key}")
        result[p].setdefault(key, [row["center"]]*2)[row["side"]] = row["value"]
    if not all(result.values()):
        raise ValueError("Missing approved endpoints")
    return result


def prepare(root, source, baseline):
    data = source / "dataset"
    body, face = load_pair(data)
    registration = data / "registration.json"
    metadata = json.loads(registration.read_text(encoding="utf-8-sig")) if registration.is_file() else {}
    require_pair(body, face, source / "calibration", metadata)
    folder = root / "models"
    base = NeutralEditor(folder, supplement={})
    spec = dict(signature=control_signature(folder),
                markers=transferable_markers(base.face.archetype, face.archetype))
    old = previous_limits(base, json.loads(baseline.read_text(encoding="utf8")))
    del base
    editor = NeutralEditor(folder, supplement=spec)
    # Never renumber or remove an existing channel. Only surface a previously hidden
    # PCA mode if its 1-sigma displacement clears the calibrated visibility threshold.
    spans = [np.ptp(m.archetype.vertices, axis=0).max()*1000 for m in (editor.body, editor.face)]
    hidden = {k for k, peak in editor.mode_mm.items()
              if k not in old["mean"] and peak < spans[int(k.startswith("face/"))]/1200}
    hidden.update(editor.peer(k) for k in list(hidden))
    additional = set(editor.controls) - old["mean"].keys() - hidden
    for preset, limits in editor.limits.items():
        for key in list(limits):
            if key not in additional:
                del limits[key]
        limits.update(old[preset])
    changes, report = calibrated_intervals(editor, additional)
    for preset, bounds in changes.items():
        editor.limits[preset].update(bounds)
    (root / "qa").mkdir(exist_ok=True)
    write_json(root / "qa/added-intervals.json", report)
    spec["limits"] = editor.limits
    path = folder / "studio_controls.json"
    write_json(path, spec)
    print(root.name, len(editor.markers.handles), "handles", len(editor.markers.indices), "landmarks",
          len(additional), "added", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.profile, args.reviewed, args.baseline)
