"""Compare local PCA budgets on one reviewed pair without changing published models."""
import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from openhuman.calibration.workflow import write_json
from openhuman.datasets.base import CustomFolderLoader
from openhuman.rigger.neutral import NeutralEditor
from scripts.train_metacha import MIN_RELATIVE_SIGMA, train_models, training_config
from scripts.validate_metacha import check_identities


def compare(root, ratios, minimums):
    body = CustomFolderLoader.load_body(root / "dataset" / "body")
    validation = CustomFolderLoader.load_body(root / "dataset" / "validation")
    results = []
    for minimum, ratio in product(minimums, ratios):
        with TemporaryDirectory(dir=root) as directory:
            path = Path(directory)
            train_models(root / "dataset", root / "calibration", path, training_config(ratio, minimum))
            editor = NeutralEditor(path)
            training = list(check_identities(editor, body, "body"))
            rows = list(check_identities(editor, validation, "validation"))
            records = json.loads((path / "mode_selection.json").read_text())
            metrics = json.loads((path / "metrics.json").read_text())
            config = metrics["body_config"]
            record = dict(energy=ratio, min_relative_sigma=minimum, samples=len(rows),
                          body_layout="reviewed" if config["regional_mode_limits"] else "adaptive",
                          body_min_relative_sigma=config["min_relative_sigma"],
                          global_retained=metrics["body"]["global_retained"], dimensions=editor.dimensions,
                          training_samples=len(training), invalid_training=sum(not r["ok"] for r in training),
                          refitted=sum(r["contact_vertices"] > 0 for r in rows + training),
                          modes={}, invalid=sum(not row["ok"] for row in rows))
            for key in ("body_mm", "head_mm"):
                errors = [r[key] for r in rows]
                record[key] = dict(mean=float(np.mean(errors)), worst=float(max(errors)))
            for name in ("shape", "joint", "face"):
                by_region = (editor.body.regional_mode_counts if name == "shape" else
                             editor.body.regional_joint_mode_counts if name == "joint" else
                             {p.name: len(p.pca_stds) for p in editor.face.patches})
                stats = records[name].values()
                total = sum(r["variance_mm2"] for r in stats)
                retained = sum(r["retained"] * r["variance_mm2"] for r in stats)
                record["modes"][name] = dict(total=sum(by_region.values()), max=max(by_region.values()),
                                             retained=retained / total if total else None,
                                             lowest_energy=min((r["retained"] for r in stats), default=None))
            results.append(record)
            print(root.name, "result", record, flush=True)
            write_json(root / "pca_comparison.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--energy", type=float, nargs="+", default=[.98, .99, .995, .999])
    parser.add_argument("--min-relative-sigma", nargs="+", type=float, default=[MIN_RELATIVE_SIGMA])
    args = parser.parse_args()
    if not all(0 < r <= 1 for r in args.energy) or not all(m > 0 for m in args.min_relative_sigma):
        parser.error("Energy must be in (0, 1] and minimum motion must be positive")
    compare(args.root, args.energy, args.min_relative_sigma)
