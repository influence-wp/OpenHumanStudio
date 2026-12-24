"""Review an immutable set of calibration inputs before fitting."""
import json
from pathlib import Path

import numpy as np

from ..core.validator import DatasetValidator
from .checks import fingerprint, validate_plan
from .geometry import crossings, inspect_geometry
from .identity import eye_components, separate_contacts
from .views import render
from .report import export_html


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def signature(dataset):
    return fingerprint("calibration-v1", dataset.archetype, dataset.samples)


def snapshot_key(out):
    return fingerprint(*[np.frombuffer((out / "archetype" / name).read_bytes(), dtype=np.uint8)
                         for name in ("archetype_meta.json", "archetype_geo.npz")])


def prepare(dataset, directory, *, bundle=None):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    arch = dataset.archetype
    validate_plan(arch)
    validate = (DatasetValidator.validate_face_dataset if arch.domain == "face"
                else DatasetValidator.validate_body_dataset)
    validate(dataset).raise_if_invalid()
    if not arch.regions or arch.default_skin_weights is None:
        raise ValueError("Provide regions and skin weights before review")
    for sample in dataset.samples:
        if sample.world_joints is not None and not np.isfinite(sample.world_joints).all():
            raise ValueError(f"Invalid joint data for {sample.sample_id}")
    arch.save(out / "archetype")
    geometry = inspect_geometry(arch)
    if arch.joint_plan and ("bd_breast_body_l" in arch.skeleton.joint_names
                            or any(name.startswith("bd_") and name.endswith("_bend") for name in arch.joint_plan.followers)):
        from .rig_audit import audit
        geometry["rig"] = audit(arch, out)
    render(arch, out / "views")
    checks = []
    eyes = eye_components(arch)
    def inspect_contacts(pairs):
        physical = separate_contacts(pairs, eyes)
        return dict(crossings=physical, eye_contacts=len(pairs) - len(physical))
    geometry.update(inspect_contacts(geometry["crossings"]))
    for sample in dataset.samples:
        pairs = crossings(sample.neutral_vertices, arch.faces)
        checks.append(dict(id=sample.sample_id, **inspect_contacts(pairs)))
    invalid = (geometry["uncovered"] or geometry["degenerate_faces"]
               or geometry.get("rig", {}).get("status") == "FAIL")
    report = dict(status="FAIL" if invalid else "REVIEW", signature=signature(dataset),
                  snapshot=snapshot_key(out), geometry=geometry, samples=checks)
    if bundle is not None:
        report["bundle"] = bundle
    write_json(out / "report.json", report)
    export_html(out, report)
    return report


def review(directory, decision, evidence):
    out = Path(directory)
    report = json.loads(read_json(out / "report.json"))
    if report["snapshot"] != snapshot_key(out):
        raise ValueError("Edited snapshot requires new calibration")
    if report["status"] == "FAIL" or decision not in ("PASS", "REVIEW", "FAIL"):
        raise ValueError("Calibration has unresolved structural errors or invalid decision")
    if not evidence.strip():
        raise ValueError("Record visual and geometric findings")
    export_html(out, dict(report, status=decision, evidence=evidence))
    write_json(out / "review.json", dict(status=decision, report=fingerprint(report), evidence=evidence))


def require_review(dataset, directory):
    if directory is None:
        raise ValueError("Calibrated assets require a reviewed calibration directory")
    out = Path(directory)
    report = json.loads(read_json(out / "report.json"))
    verdict = json.loads(read_json(out / "review.json"))
    if (report["status"] != "REVIEW" or verdict["status"] != "PASS"
            or not verdict["evidence"].strip() or verdict["report"] != fingerprint(report)
            or report["snapshot"] != snapshot_key(out)
            or report["signature"] != signature(dataset)):
        raise ValueError("Calibration is stale or has not passed review")
