"""Paired neutral training for the metacha editor. Calibration review precedes both fits."""
import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from openhuman.calibration.workflow import require_pair, write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.trainer.train_body import BodyTrainer, BodyTrainConfig
from openhuman.trainer.train_face import FaceTrainer, FaceTrainConfig
from openhuman.trainer.paired import presets


def validate_pair(body, face):
    a, h = body.archetype, face.archetype
    ids, fade = h.body_vertex_indices, h.attachment_weights
    if a.character_type != h.character_type or a.up_axis != h.up_axis:
        raise ValueError("Head and body must share a model type and orientation")
    if (ids is None or ids.shape != (h.num_vertices,) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= a.num_vertices or np.unique(ids).size != len(ids)
            or fade is None or fade.shape != ids.shape or not np.isfinite(fade).all()
            or fade.min() < 0 or fade.max() > 1 or not fade.any()):
        raise ValueError("Invalid head-to-body correspondence")
    mask = np.zeros(a.num_vertices, dtype=bool)
    mask[ids] = True
    inside = mask[a.faces]
    cut = np.unique(a.faces[inside.any(1) & ~inside.all(1)])
    if np.any(fade[np.isin(ids, cut)] > 0):
        raise ValueError("Head offsets must vanish at the cut")
    if not np.array_equal(ids[h.faces], a.faces[inside.all(1)]):
        raise ValueError("Face indices do not match the registered body topology")
    # A cropped head renumbers both joints and vertices. Compare by name.
    if h.skeleton is not None:
        for j, v in h.skeleton.surface_joint_vertex_map.items():
            name = h.skeleton.joint_names[j]
            k = a.skeleton.joint_names.index(name)
            hp, bp = h.skeleton.parent_indices[j], a.skeleton.parent_indices[k]
            if (not 0 <= v < len(ids) or a.skeleton.surface_joint_vertex_map.get(k) != ids[v]
                    or min(hp, bp) < 0 or h.skeleton.joint_names[hp] != a.skeleton.joint_names[bp]):
                raise ValueError(f"Inconsistent head surface anchor for {name}")
    if [s.sample_id for s in body.samples] != [s.sample_id for s in face.samples]:
        raise ValueError("Body and head identities differ")
    for b, f in zip(body.samples, face.samples):
        offset = b.neutral_vertices[ids] - f.neutral_vertices
        if np.ptp(offset, axis=0).max() > 1e-5:
            raise ValueError(f"Unregistered head vertices for {b.sample_id}")


def load_pair(directory):
    body = CustomFolderLoader.load_body(directory / "body")
    face = CustomFolderLoader.load_face(directory / "face")
    validate_pair(body, face)
    return body, face


def training_config():
    body = BodyTrainConfig(
        min_global_modes=8, max_global_modes=64, max_regional_modes=24, joint_k_nearest=96,
        variance_ratio=.99995,
        train_skin_pca=False, synthesize_geometric_skin_variation=False,
    )
    face = FaceTrainConfig(max_patch_modes=44, variance_ratio=.9999999, train_face_skin_pca=False)
    return body, face


def train(directory, reports, models):
    body, face = load_pair(directory)
    registration = directory / "registration.json"
    metadata = json.loads(registration.read_text(encoding="utf-8-sig")) if registration.is_file() else {}
    require_pair(body, face, reports, metadata)
    body_cfg, face_cfg = training_config()
    body_model, bm = BodyTrainer(body_cfg).train(body, calibration=reports / "body")
    print(bm, flush=True)
    face_model, fm = FaceTrainer(face_cfg).train(face, calibration=reports / "face")
    print(fm, flush=True)
    examples = presets(body_model, face_model.patch_model, body, metadata) if metadata else {}
    body_model.save(models / "body_model")
    face_model.save(models / "face_package")
    write_json(models / "metrics.json", dict(body=asdict(bm), face=asdict(fm),
                                             body_config=asdict(body_cfg), face_config=asdict(face_cfg)))
    write_json(models / "editor.json", dict(name=body.archetype.name, kind=body.archetype.character_type,
                                           presets=examples))
    from openhuman.calibration.controls import fit_control_intervals
    from openhuman.rigger.neutral import NeutralEditor
    fit_control_intervals(NeutralEditor(models), models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "calibrate", "train"))
    parser.add_argument("--profile", default="anny", help="anny, smal or a unique name for a custom dataset")
    parser.add_argument("--smal-dir", type=Path, default=Path("data/SMAL"))
    parser.add_argument("--output", type=Path, default=Path("outputs/metacha"))
    parser.add_argument("--dataset", type=Path, help="Registered custom dataset with body/ and face/")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", args.profile):
        parser.error("Invalid model id")
    if args.stage == "prepare" and args.profile not in ("anny", "smal") and not args.dataset:
        parser.error("Custom profiles require --dataset with paired registered body and face meshes")
    root = args.output / args.profile
    dataset = args.dataset or root / "dataset"
    reports = root / "calibration"
    if args.stage == "train":
        train(dataset, reports, root / "models")
    else:
        from openhuman.calibration import component
        producer = component("calibration.paired")
        if args.stage == "prepare" and args.dataset is None:
            producer.prepare_pair(root, args.profile, args.smal_dir)
        else:
            producer.calibrate(dataset, reports)


if __name__ == "__main__":
    main()
