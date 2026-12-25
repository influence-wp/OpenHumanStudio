"""Compare joint placement policies on exactly the same neutral meshes and slider commands."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from openhuman.calibration.controls import reversed_on_mirror
from openhuman.calibration.joint_distance import JointDistance
from openhuman.calibration.workflow import write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.trainer.paired import reconstructed
from scripts.validate_metacha import reviewed_pair


class BindingStudy:
    def __init__(self, editor):
        self.editor = editor
        arch = editor.body.archetype
        sk = arch.skeleton
        self.names = sk.joint_names
        self.core = sk.core_joint_indices
        self.inside = self.core + sk.dependent_joint_indices
        self.distance = editor.distance if editor.inside else JointDistance(arch)
        estimator = editor.body.joint_estimator
        self.volume = csr_matrix(estimator.vertex_joint_matrix.T)
        matrix = estimator.joint_joint_matrix
        self.dep = [i for i in sk.dependent_joint_indices if "_null" not in self.names[i]
                    and np.any(np.delete(matrix[:, i], i))]
        self.follow = matrix[:, self.dep].T

    def variants(self, result, state, base=None):
        """Remove only the explicit joint offsets. Keep skin, scale, floor and surface anchors fixed."""
        v, j = result["vertices"], result["world_joints"]
        fk = j.copy()
        if state.joint_deltas is not None:
            fk -= state.joint_deltas * (state.uniform_scale * state.vertex_delta_scale)
        offsets = self.editor.body.follower_offsets[self.dep]*state.uniform_scale
        fk[self.dep] = self.follow @ fk + offsets
        rows = {"fk": fk, "selected": j}
        volume = self.volume @ v
        for label, ids in (("live", self.editor.bind_ids), ("all", self.core)):
            row = fk.copy()
            row[ids] = volume[ids]
            rows[label] = row
        if base is not None:
            rows["fixed"] = fk + (base["selected"] - base["fk"])
        for label, row in rows.items():
            if label not in ("selected", "fk"):
                row[self.dep] = self.follow @ row + offsets
        if base is None:
            absolute = j.copy()
            absolute[self.dep] = self.follow @ j
            rows["absolute"] = absolute
        return rows

    def identities(self, dataset):
        records = {}
        for sample, result, _ in reconstructed(self.editor, dataset):
            state = self.editor.prepare("_reconstruction", {}).body_state
            for name, j in self.variants(result, state).items():
                stats = records.setdefault(name, dict(errors=[], outside=0))
                stats["errors"].append(np.linalg.norm(j - sample.world_joints, axis=1)*1000)
                stats["outside"] += int(self.distance(result["vertices"], j)[self.inside].max() > .001)
        for stats in records.values():
            errors = np.asarray(stats.pop("errors"))
            rms = np.sqrt(np.mean(errors**2, axis=0))
            stats.update(count=len(errors), core_mm=float(np.sqrt(np.mean(errors[:, self.core]**2))),
                         dependent_mm=float(np.sqrt(np.mean(errors[:, self.dep]**2))) if self.dep else None,
                         by_joint_mm={self.names[i]: float(rms[i]) for i in self.core})
        return records

    def probes(self, levels):
        records = {}
        e = self.editor
        for preset, result in e.baselines.items():
            base = self.variants(result, e.prepare(preset, {}).body_state)
            base["fixed"] = base["selected"]
            for key in e.controls:
                if e.secondary(key):
                    continue
                group = "bone" if key.startswith("joint/") else "soft"
                for bound in e.limits[preset][key]:
                    if not bound:
                        continue
                    for level in levels:
                        value = bound*level
                        char = e.prepare(preset, {key: value}, not reversed_on_mirror(key))
                        result = char.evaluate_body_fast(False)
                        rows = self.variants(result, char.body_state, base)
                        for name, j in rows.items():
                            stats = records.setdefault(group, {}).setdefault(
                                name, dict(count=0, outside=0, reversed=0, max_drift_mm=0., worst=None))
                            stats["count"] += 1
                            stats["outside"] += int(self.distance(result["vertices"], j)[self.inside].max() > .001)
                            a, b = j-j[e.parents], base[name]-base[name][e.parents]
                            stats["reversed"] += int(np.any(((a*b).sum(1) <= 0) & ((b*b).sum(1) > 1.e-12)))
                            drift = (j-base[name]) - (rows["fk"]-base["fk"])
                            mm = 1000*np.linalg.norm(drift[self.core]-drift[0], axis=1)
                            if mm.max() > stats["max_drift_mm"]:
                                stats["max_drift_mm"] = float(mm.max())
                                stats["worst"] = [preset, key, value, self.names[self.core[mm.argmax()]]]
            print(preset, "done", flush=True)
        return records


def compare(root, levels):
    editor, body = reviewed_pair(root)
    study = BindingStudy(editor)
    report = dict(bind_joints=editor.info.get("bind_joints", {}), body=study.identities(body))
    validation = root / "dataset" / "validation"
    if validation.is_dir():
        report["validation"] = study.identities(CustomFolderLoader.load_body(validation))
    path = root / "qa" / "binding.json"
    path.parent.mkdir(exist_ok=True)
    write_json(path, report)
    report.update(levels=levels, edits=study.probes(levels))
    write_json(path, report)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--levels", type=float, nargs="+", default=[.5, 1.])
    args = parser.parse_args()
    if not all(0 < level <= 1. for level in args.levels):
        parser.error("Levels must be in (0, 1]")
    compare(args.root, args.levels)
