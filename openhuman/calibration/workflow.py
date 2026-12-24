"""Verify the portable review and dataset signatures without importing the producer."""
import json
from pathlib import Path

import numpy as np

from .checks import fingerprint


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def signature(dataset):
    return fingerprint("calibration-v1", dataset.archetype, dataset.samples)


def snapshot_key(out):
    return fingerprint(*[np.frombuffer((out / "archetype" / name).read_bytes(), dtype=np.uint8)
                         for name in ("archetype_meta.json", "archetype_geo.npz")])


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


def require_pair(body, face, directory, metadata):
    directory = Path(directory)
    ids = []
    for name, ds in (("body", body), ("face", face)):
        require_review(ds, directory / name)
        ids.append(json.loads(read_json(directory / name / "report.json")).get("bundle"))
    manifest = directory / "pair.json"
    if not any(ids) and not manifest.exists():
        return  # Legacy, individually reviewed assets.
    expected = dict(format="metacha.pair/1", body=signature(body), face=signature(face),
                    metadata=fingerprint(metadata))
    if (not manifest.is_file() or json.loads(read_json(manifest)) != expected
            or ids != [fingerprint(expected)] * 2):
        raise ValueError("Mismatched calibration bundle or registration metadata")
