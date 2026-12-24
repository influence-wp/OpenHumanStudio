"""Versioned evidence. Cases are data for retrieval, never executable rules."""
from pathlib import Path
import json

import numpy as np

from .checks import fingerprint
from .workflow import read_json, write_json


def describe(arch):
    s = arch.skeleton
    degree = np.bincount(s.parent_indices[1:], minlength=s.num_joints)
    spans = np.sort(np.ptp(arch.vertices, axis=0))
    return dict(forks=int((degree > 1).sum()), tips=int((degree == 0).sum()),
                joints=s.num_joints, spans=(spans/spans[-1]).tolist(),
                regions=sorted(r.name for r in arch.regions))


def remember(library, dataset, directory, note):
    from .workflow import require_review
    if not note.strip():
        raise ValueError("Empty calibration lesson")
    require_review(dataset, directory)
    review = json.loads(read_json(Path(directory) / "review.json"))
    arch = dataset.archetype
    case = dict(structure=describe(arch), evidence=review,
                joint_plan=vars(arch.joint_plan) if arch.joint_plan else None,
                skeleton=arch.skeleton.to_dict(),
                lesson=note, version=1)
    root = Path(library)
    root.mkdir(parents=True, exist_ok=True)
    feedback = Path(directory) / "feedback.json"
    if feedback.exists():
        result = json.loads(read_json(feedback))
        if result["topology"] != fingerprint(arch.faces):
            raise ValueError("Feedback topology mismatch")
        case["feedback"] = result
    key = fingerprint(case)
    path = root / (key + ".json")
    if not path.exists():
        write_json(path, case)
    return key


def nearest(library, arch):
    target = describe(arch)
    matches = []
    for path in Path(library).glob("*.json"):
        case = json.loads(read_json(path))
        if fingerprint(case) != path.stem:
            continue
        ref = case["structure"]
        cost = sum(abs(ref[k]-target[k])/max(ref[k], target[k], 1)
                   for k in ("tips", "forks", "joints"))
        cost += np.linalg.norm(np.subtract(ref["spans"], target["spans"]))
        matches.append((float(cost), path.stem, case["lesson"],
                        sorted(set(target["regions"]) & set(ref["regions"]))))
    return sorted(matches)[:5]
