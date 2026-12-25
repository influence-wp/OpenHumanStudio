"""Paired neutral training for the metacha editor. Calibration review precedes both fits."""
import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from openhuman.calibration.workflow import require_pair, write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.trainer.train_body import BodyTrainer, BodyTrainConfig
from openhuman.trainer.train_face import FaceTrainer, FaceTrainConfig
from openhuman.trainer.paired import fit_bindings, presets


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


REGIONAL_ENERGY = .995
MIN_RELATIVE_SIGMA = 2 / (3 * 800)  # 2 px peak motion at 3 sigma over an 800 px body or head.


def training_config(energy=REGIONAL_ENERGY, min_relative_sigma=MIN_RELATIVE_SIGMA):
    body = BodyTrainConfig(
        min_global_modes=8, max_global_modes=64, max_regional_modes=24, joint_k_nearest=96,
        variance_ratio=.99995, regional_variance_ratio=energy, min_relative_sigma=min_relative_sigma,
        train_skin_pca=False, synthesize_geometric_skin_variation=False,
    )
    face = FaceTrainConfig(max_patch_modes=44, variance_ratio=energy, min_relative_sigma=min_relative_sigma,
                           train_face_skin_pca=False)
    return body, face


def calibrated_config(config, arch, metadata):
    """Use only a reviewed target's topology-specific capacities when supplied."""
    layout = metadata.get("body_pca")
    if layout is None:
        return config
    if not isinstance(layout, dict):
        raise ValueError("Invalid body PCA layout")
    counts, global_modes = layout.get("shape_limits"), layout.get("global_modes")
    if (not isinstance(counts, dict) or set(counts) != {r.name for r in arch.regions}
            or any(type(n) is not int or n <= 0 for n in [global_modes, *counts.values()])
            or any(r.symmetric_partner and counts[r.name] != counts[r.symmetric_partner] for r in arch.regions)):
        raise ValueError("Body PCA capacities must match the reviewed region names and mirror pairs")
    # A reviewed layout targets the leading non-degenerate modes in each patch.
    # Inspect fine details at patch scale (one pixel over the full ±3σ travel at 1600 px).
    return replace(config, regional_mode_limits=counts, regional_variance_ratio=1.,
                   min_relative_sigma=1 / (6 * 1600), max_global_modes=global_modes,
                   min_global_modes=min(config.min_global_modes, global_modes))


def train_models(directory, reports, models, config):
    body, face = load_pair(directory)
    registration = directory / "registration.json"
    metadata = json.loads(registration.read_text(encoding="utf-8-sig")) if registration.is_file() else {}
    require_pair(body, face, reports, metadata)
    body_cfg, face_cfg = config
    body_cfg = calibrated_config(body_cfg, body.archetype, metadata)
    bt, ft = BodyTrainer(body_cfg), FaceTrainer(face_cfg)
    body_model, bm = bt.train(body, calibration=reports / "body")
    print(bm, flush=True)
    face_model, fm = ft.train(face, calibration=reports / "face")
    print(fm, flush=True)
    fit_local = bm.global_retained < REGIONAL_ENERGY
    examples = presets(body_model, face_model.patch_model, body, metadata, fit_local) if metadata else {}
    body_model.save(models / "body_model")
    face_model.save(models / "face_package")
    write_json(models / "metrics.json", dict(body=asdict(bm), face=asdict(fm),
                                             body_config=asdict(body_cfg), face_config=asdict(face_cfg)))
    write_json(models / "editor.json", dict(name=body.archetype.name, kind=body.archetype.character_type,
                                           presets=examples, fit_local=fit_local, extended_controls=True,
                                           conform_roots=metadata.get("conform_roots", [])))
    write_json(models / "mode_selection.json", dict(**bt.retention, face=ft.retention))
    return body


def train(directory, reports, models):
    config = training_config()
    body = train_models(directory, reports, models, config)
    from openhuman.calibration.controls import fit_control_intervals
    from openhuman.rigger.neutral import NeutralEditor
    # A control supplement belongs to the previous model. New training embeds the reviewed markers.
    (models / "studio_controls.json").unlink(missing_ok=True)
    editor = NeutralEditor(models)
    bindings, editor.info["inside_joints"] = fit_bindings(editor, body)
    editor.info["bind_joints"] = {name: entry["follow_shape"] for name, entry in bindings.items()}
    write_json(models / "editor.json", editor.info)
    write_json(models / "bind_fit.json", bindings)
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
