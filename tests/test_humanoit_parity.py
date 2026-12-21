"""Use Humanoit's actual solver with the same MHR bases, tapes and targets."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from openhuman.core import BodyModel


def test_humanoit_raw_parity():
    root = Path(__file__).resolve().parents[1]
    node = root / "benchmarks/node22/node.exe"
    path = root / "outputs/industrial_v2/models/body_model"
    if (
        not node.exists()
        or not (root / "benchmarks/humanoit/src/epic/solve.js").exists()
        or not path.exists()
    ):
        pytest.skip("Requires local Humanoit benchmark, Node and MHR assets")
    m = BodyModel.load(path)
    specs = m.archetype.measurements
    tapes = []
    contours = []
    hierarchy = {}
    for c in specs:
        hierarchy.setdefault(c.solve_stage, ([], c.solve_regions))[0].append(c.name)
        kind = c.kind.lower()
        contours.append(
            dict(
                name=c.name,
                type="Semantic" if kind == "semantic" else "Axis" if kind in ("axis", "height") else "Length",
                weights=c.semantic_weights,
            )
        )
        if c.triangle_samples:
            tape = [ids + w for ids, w in c.triangle_samples]
        elif c.edge_samples:
            tape = [[i, j, j, t, 1 - t, 0] for i, j, t in c.edge_samples]
        else:
            tape = [[i, i, i, 1, 0, 0] for i in c.vertex_indices]
        if kind == "circumference":
            tape += tape[:1]
        tapes.append(tape)
    V = m.archetype.num_vertices
    B = m.identity_vertex_eval_matrix.reshape(V, 3, -1)
    used = {i for t in tapes for row in t for i in row[:3]}
    ix, cols = np.nonzero(np.any(B != 0, axis=1) & np.isin(np.arange(V), list(used))[:, None])
    data = dict(
        globalCount=m.num_global_modes,
        rawNames=m.raw_control_names,
        globalBasis=m._g2r_np.ravel().tolist(),
        base=(100 * m._mean_v_np.astype(float)).ravel().tolist(),
        basisOffsets=np.r_[0, np.bincount(ix, minlength=V).cumsum()].tolist(),
        basisIds=cols.tolist(),
        basis=(100 * B[ix, :, cols].astype(float)).ravel().tolist(),
        contours=contours,
        hierarchy=[hierarchy[k] for k in sorted(hierarchy)],
    )
    targets = [
        {
            "Height": 1.784,
            "Upper Arm Length": 0.313,
            "Lower Arm Length": 0.253,
            "Forearm": 0.246,
            "Bicep": 0.248,
        },
        {"Upper Arm Length": 0.355},
        {"Lower Arm Length": 0.2172},
        {"Bicep": 0.5377},
        {"Bicep": 0.39},
        {"Bicep": 0.45},
        {"Height": 2.20},
        {"Wrist": 0.19},
        {"Forearm": 0.29},
        {"Height": 1.73, "Waist": 0.90, "Chest": 0.95},
        {"Fat": 0.5},
    ]
    js = """import {makeFitter} from './benchmarks/humanoit/src/epic/solve.js';
import fs from 'node:fs';
    const [data,tapes,ts]=JSON.parse(fs.readFileSync(0,'utf8'));
    const f=makeFitter(data,tapes);
    console.log(JSON.stringify(ts.map(t=>Array.from(f.solve(t).raw))))"""
    ts = [
        {
            i: (t[c.name] - c.semantic_bias if c.kind == "semantic" else t[c.name] * 100)
            for i, c in enumerate(specs)
            if c.name in t
        }
        for t in targets
    ]
    ref = json.loads(
        subprocess.check_output(
            [str(node), "--input-type=module", "-e", js],
            cwd=root,
            input=json.dumps([data, tapes, ts]).encode(),
        )
    )
    for t, r in zip(targets, ref):
        s = m.create_state()
        s.measurement_targets = t
        m.solve_measurements(s, return_measurements=False)
        raw = m.compose_raw_controls_np(s)[0]
        np.testing.assert_allclose(raw, r, atol=1e-5, rtol=0, err_msg=str(t))
    for scale in (0.8, 1.2):
        s = m.create_state()
        s.uniform_scale = scale
        s.measurement_targets = {k: scale * v for k, v in targets[0].items()}
        m.solve_measurements(s, return_measurements=False)
        np.testing.assert_allclose(m.compose_raw_controls_np(s)[0], ref[0], atol=1e-5, rtol=0)


def test_humanoit_metric_ranges():
    import gzip
    from types import SimpleNamespace
    from openhuman.core.body_extensions import compute_variable_measurement_ranges

    root = Path(__file__).resolve().parents[1]
    node = root / "benchmarks/node22/node.exe"
    asset = next((root / "benchmarks/humanoit_home").rglob("form-v1.bin"), None)
    js = root / "benchmarks/humanoit/src/epic/ranges.js"
    if not (asset and node.exists() and js.exists()):
        pytest.skip("Requires local Humanoit ranges, form asset and Node")
    with gzip.open(asset) as stream:
        size = int.from_bytes(stream.read(8)[4:], "little")
        contours = json.loads(stream.read(size))["contours"]
    cases = [
        (height, settings)
        for height in (125, 135, 178.4, 220, 230)
        for settings in ({}, {"scaleByHeight": False}, {"scale": 1.2}, {"unlock": True})
    ]
    script = """
        import {createRanges} from './benchmarks/humanoit/src/epic/ranges.js'
        import {readFileSync} from 'node:fs'
        const [contours,cases] = JSON.parse(readFileSync(0,'utf8'))
        const {ranges} = createRanges({contours},{fitter:{G:0,D:0}})
        console.log(JSON.stringify(cases.map(([h,s])=>ranges([h],{},s))))
    """
    reference = json.loads(subprocess.check_output(
        [node, "--input-type=module", "-e", script], cwd=root,
        input=json.dumps([contours, cases]).encode(),
    ))
    for (height, settings), expected in zip(cases, reference):
        for c, bounds in zip(contours, expected):
            if c["type"] == "Semantic":
                continue
            spec = SimpleNamespace(name=c["name"], kind=c["type"])
            actual = compute_variable_measurement_ranges(
                [spec], height / 100, {},
                scale_by_height=settings.get("scaleByHeight", True),
                uniform_scale=settings.get("scale", 1.0),
                unlock=settings.get("unlock", False),
            )[spec.name]
            for key in ("min", "max"):
                assert actual[key] == pytest.approx(bounds[key] / 100, abs=5.01e-5)
