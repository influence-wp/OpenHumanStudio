"""Paired neutral training for the metacha editor. Calibration review precedes both fits."""
import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from openhuman.calibration.identity import register_identities
from openhuman.calibration.measurements import calibrate_measurements
from openhuman.calibration.profiles import body_regions, head_dataset
from openhuman.calibration.workflow import prepare, require_review, write_json
from openhuman.datasets.anny_body import AnnyBodyAdapter
from openhuman.datasets.base import BodyDataset, CustomFolderLoader
from openhuman.datasets.smal import load_smal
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


def make_dataset(profile, directory, smal_dir):
    if profile == "anny":
        ds = AnnyBodyAdapter.sample_body_dataset(216, include_rom_poses=False, include_face_changes=True, seed=42)
        ds.samples, evaluation = ds.samples[:192], ds.samples[192:]
        regressor = None
    else:
        ds, evaluation, regressor = load_smal(smal_dir)
    info = register_identities(ds, evaluation, regressor=regressor)
    save_pair(ds, evaluation, directory, info)


def save_pair(ds, evaluation, directory, info):
    if ds.archetype.name == "SMAL v1.0":
        from openhuman.calibration.smal import prepare_smal
        prepare_smal(ds, evaluation, info)
    body_regions(ds.archetype)
    calibrate_measurements(ds, evaluation, info)
    face = head_dataset(ds)
    validate_pair(ds, face)
    CustomFolderLoader.save_body(ds, directory / "body")
    CustomFolderLoader.save_face(face, directory / "face")
    if evaluation:
        CustomFolderLoader.save_body(BodyDataset(ds.archetype, evaluation), directory / "validation")
    write_json(directory / "registration.json", info)


def calibrate(directory, out):
    body, face = load_pair(directory)
    for key, dataset in (("body", body), ("face", face)):
        report = prepare(dataset, out / key)
        print(key, report["status"], out / key / "report.html", flush=True)


def training_config(arch):
    # Use the sampling resolution of the registered surface, in its own units.
    triangles = arch.vertices[arch.faces]
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    body = BodyTrainConfig(
        min_global_modes=8, max_global_modes=64, max_regional_modes=24, joint_k_nearest=96,
        variance_ratio=.99995, displacement_smoothing_m=float(np.median(edges)),
        train_skin_pca=False, synthesize_geometric_skin_variation=False,
    )
    face = FaceTrainConfig(max_patch_modes=44, variance_ratio=.9999999, train_face_skin_pca=False)
    return body, face


def train(directory, reports, models):
    body, face = load_pair(directory)
    for key, dataset in (("body", body), ("face", face)):
        require_review(dataset, reports / key)
    body_cfg, face_cfg = training_config(body.archetype)
    body_model, bm = BodyTrainer(body_cfg).train(body, calibration=reports / "body")
    print(bm, flush=True)
    face_model, fm = FaceTrainer(face_cfg).train(face, calibration=reports / "face")
    print(fm, flush=True)
    registration = directory / "registration.json"
    examples = presets(body_model, face_model.patch_model, body,
                       json.loads(registration.read_text(encoding="utf8"))) if registration.exists() else {}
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
    if args.stage == "prepare" and args.dataset is None:
        make_dataset(args.profile, dataset, args.smal_dir)
    if args.stage == "train":
        train(dataset, reports, root / "models")
    else:
        calibrate(dataset, reports)


if __name__ == "__main__":
    main()
