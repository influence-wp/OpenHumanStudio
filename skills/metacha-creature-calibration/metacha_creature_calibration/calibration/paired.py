"""Build matching body and head assets without loading a trainer."""
import json
from pathlib import Path

import numpy as np

from ..datasets.base import BodyDataset, CustomFolderLoader
from ..datasets.smal import load_smal
from .face_landmarks import mark_head, check_markers
from .identity import register_identities
from .measurements import calibrate_measurements
from .profiles import anny_body_pca, body_regions, calibrate_ranks, head_dataset
from .workflow import fingerprint, prepare, signature, write_json


def validate_pair(body, face):
    a, h = body.archetype, face.archetype
    check_markers(h)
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


def make_dataset(profile, directory, smal_dir):
    if profile == "anny":
        from ..datasets.anny import sample_anny
        ds = sample_anny()
        ds.samples, evaluation = ds.samples[:192], ds.samples[192:]
        regressor = None
    elif profile == "smal":
        ds, evaluation, regressor = load_smal(smal_dir)
    else:
        raise ValueError("Custom assets require an existing paired dataset.")
    info = register_identities(ds, evaluation, regressor=regressor)
    save_pair(ds, evaluation, directory, info)


def save_pair(ds, evaluation, directory, info):
    smal = ds.archetype.name == "SMAL v1.0"
    if smal:
        from .smal import prepare_smal
        prepare_smal(ds, evaluation, info)
    body_regions(ds.archetype)
    if ds.archetype.name == "metacha_anny":
        info["body_pca"] = anny_body_pca(ds.archetype)
        info["conform_roots"] = ["wrist.L", "wrist.R", "foot.L", "foot.R"]
    calibrate_measurements(ds, evaluation, info)
    calibrate_ranks(ds)
    face = head_dataset(ds)
    mark_head(face.archetype)
    if smal:
        from .smal_face import add_face_support
        add_face_support(ds, face, evaluation)
    validate_pair(ds, face)
    CustomFolderLoader.save_body(ds, directory / "body")
    CustomFolderLoader.save_face(face, directory / "face")
    if evaluation:
        CustomFolderLoader.save_body(BodyDataset(ds.archetype, evaluation), directory / "validation")
    write_json(directory / "registration.json", info)


def calibrate(directory, out):
    body, face = load_pair(directory)
    reg = directory / "registration.json"
    metadata = json.loads(reg.read_text(encoding="utf-8-sig")) if reg.is_file() else {}
    manifest = dict(format="metacha.pair/1", body=signature(body), face=signature(face),
                    metadata=fingerprint(metadata))
    for key, dataset in (("body", body), ("face", face)):
        report = prepare(dataset, out / key, bundle=fingerprint(manifest))
        print(key, report["status"], out / key / "report.html", flush=True)
    write_json(out / "pair.json", manifest)


def prepare_pair(root, profile, smal_dir, dataset=None):
    directory = root / "dataset"
    if dataset is None:
        if directory.exists():
            raise FileExistsError("Keep the original dataset. Choose another output or use --dataset.")
        make_dataset(profile, directory, smal_dir)
    elif Path(dataset).resolve() != directory.resolve():
        if directory.exists():
            raise FileExistsError(directory)
        body, face = load_pair(dataset)
        if not any(k.startswith(('handle.', 'detail.')) for k in face.archetype.landmarks):
            mark_head(face.archetype)
        CustomFolderLoader.save_body(body, directory / "body")
        CustomFolderLoader.save_face(face, directory / "face")
        reg = dataset / "registration.json"
        if reg.exists():
            write_json(directory / reg.name, json.loads(reg.read_text(encoding="utf-8-sig")))
        if (dataset / "validation").is_dir():
            val = CustomFolderLoader.load_body(dataset / "validation")
            CustomFolderLoader.save_body(val, directory / "validation")
    calibrate(directory, root / "calibration")
