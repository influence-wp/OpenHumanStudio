"""Collect model-space fit evidence for replay across calibration revisions."""
from collections import Counter

import numpy as np

from .checks import fingerprint, region_weights
from .geometry import crossings


def evaluate_cases(model, cases):
    arch = model.archetype
    specs = {m.name: m for m in arch.measurements}
    masks = region_weights(arch)
    faces = arch.faces
    neutral = model.evaluate_fast_interactive(model.create_state(), evaluate_pose=False)["vertices"]
    baseline = {tuple(sorted(pair)) for pair in crossings(neutral, faces)}
    results = []
    for targets in cases:
        if not isinstance(targets, dict) or not set(targets) <= specs.keys():
            raise ValueError("Unknown target measurement")
        state = model.create_state()
        state.measurement_targets = dict(targets)
        if targets:
            model.solve_measurements(state, return_measurements=False)
        fit = model.evaluate_fast_interactive(state, evaluate_pose=False)
        pairs = {tuple(sorted(pair)) for pair in crossings(fit["vertices"], faces)}
        new = sorted(pairs - baseline)
        regions = Counter()
        if new and arch.regions:
            for row in masks[faces[np.asarray(new)]].mean((1, 2)):
                regions[arch.regions[row.argmax()].name if row.max() else "unassigned"] += 1
        actual = {k: float(fit["measurements"][k]) for k in targets}
        errors = {k: actual[k] - value for k, value in targets.items()}
        results.append(dict(targets=targets, actual=actual, errors=errors, total_pairs=len(pairs),
                            new_pairs=new, dominant_regions=dict(regions)))
    return dict(topology=fingerprint(faces), neutral_pairs=len(baseline), results=results)
