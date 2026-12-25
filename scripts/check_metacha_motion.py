"""Validate native-rate captures and retargeted motions on the same edited ANny bind pose."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from openhuman.anim_driver.cmu import read_bvh
from openhuman.anim_driver.head_rig import bind_performance, facial_inputs
from openhuman.anim_driver.performance import expression_probe, facial_clip, inspect_motion, timeline
from openhuman.calibration.oral import MouthContacts
from openhuman.rigger.neutral import NeutralEditor
from openhuman.studio_app.appearance import dental_meshes
from openhuman.studio_app.metacha import NeutralEdit, solve
from scripts.check_metacha_mouth import dental_endpoints, opposing_bite


def bind(model, edit, asset, device):
    body, _ = solve(model, edit)
    arch = model.body.archetype
    _, teeth, _ = next(dental_meshes(model, body["vertices"], edit.appearance))
    return bind_performance(arch, body, teeth, asset).to(device)


def stress_curves(rig):
    """Sweep intermediate amplitudes. Full single-channel poses run in controls."""
    names = rig.schema.gui_control_names
    rows = []
    for name in names:
        rows.extend({name: i/10.} for i in range(1, 10))
    for aperture in (.25, .5, .75, 1.):
        for group in ("mouthClose", "mouthPucker", "mouthFunnel", "mouthSmile", "mouthFrown",
                      "mouthUpperUp", "mouthLowerDown", "jawLeft", "jawRight", "jawForward", "tongueOut"):
            for amount in (.5, 1.):
                pair = {k: amount for k in names if k.startswith(group)}
                rows.append(dict(jawOpen=aperture, **pair))
        rows.extend([
            dict(jawOpen=aperture, mouthSmileLeft=.75, mouthSmileRight=.75, cheekSquintLeft=.4,
                 cheekSquintRight=.4, mouthUpperUpLeft=.35, mouthUpperUpRight=.35),
            dict(eyeBlinkLeft=1., eyeBlinkRight=1., eyeSquintLeft=aperture, eyeSquintRight=aperture,
                 cheekSquintLeft=aperture, cheekSquintRight=aperture),
            dict(jawOpen=aperture, mouthClose=1., mouthFunnel=.3),
            dict(eyeBlinkLeft=aperture, eyeBlinkRight=aperture, eyeLookDownLeft=.8, eyeLookDownRight=.8),
        ])
    values = np.array([[row.get(k, 0.) for k in names] for row in rows])
    return rows, (None, facial_inputs(rig, values), None, None)


def main(args):
    if args.edit and args.edit.resolve() == args.output.resolve():
        raise ValueError("Use a separate path for the motion report and the input edit")
    model = NeutralEditor(args.models)
    contacts = MouthContacts(model.body.archetype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.body and len(args.face) != len(args.body):
        raise ValueError("Pair one --body and one --face per clip")
    if args.edit:
        data = json.loads(args.edit.read_text(encoding="utf-8-sig"))
        edits = [NeutralEdit.model_validate(data.get("edit", data))]
    else:
        edits = [NeutralEdit(preset=k) for k in args.preset or model.baselines]
    trials = [(e.preset, e) for e in edits]
    if args.dental_endpoints:
        variants = [opposing_bite(), *dental_endpoints(model)]
        trials = [(e.preset+"/"+key, e.model_copy(update={"appearance": {**e.appearance, **props}}))
                  for e in edits for key, props in variants]
    report = {}
    for label, edit in trials:
        rig = bind(model, edit, args.rig, device)
        names = rig.schema.gui_control_names
        cases = {}
        if not args.body or args.stress:
            endpoints = np.vstack((np.zeros(len(names)), np.eye(len(names))))
            cases["controls"] = (None, facial_inputs(rig, endpoints), None, None)
        if args.stress:
            rows, cases["stress"] = stress_curves(rig)
        if args.dental_endpoints:
            # Tight cusps can collide before the first tenth of horizontal travel.
            amounts = [.01, .025, .05, *[i/10 for i in range(1, 10)], .95]
            excursions = [{key: amount} for key in ("jawForward", "jawLeft", "jawRight") for amount in amounts]
            horizontal = [[row.get(k, 0.) for k in names] for row in excursions]
            cases["excursions"] = (None, facial_inputs(rig, horizontal), None, None)
        if args.probe:
            cases["probe"] = timeline(rig, expression_probe(names))
        for i, face in enumerate(args.face):
            clip = facial_clip(face, names)
            cases[face.name] = timeline(rig, clip)
            if args.body:
                path = args.body[i]
                cases[path.name+"+"+face.name] = timeline(rig, clip, read_bvh(path))
        for name, frames in cases.items():
            inputs = rows if name == "stress" else excursions if name == "excursions" else None
            result = inspect_motion(model, contacts, rig, frames, inputs)
            if name == "controls":
                result["failed_controls"] = [(["neutral"]+names)[i] for i in result["failures"]]
            key = label+"/"+name
            report[key] = result
            print(key, result["frames"], "frames,", result["by_check"],
                  "max crown error (mm)", round(max(result["max_crown_error_mm"].values()), 6), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return int(any(v["failed"] for v in report.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--face", action="append", type=Path, default=[])
    parser.add_argument("--body", action="append", type=Path, default=[])
    parser.add_argument("--stress", action="store_true", help="单通道逐级扫描、下颌与唇舌联动、闭唇距离")
    parser.add_argument("--probe", action="store_true", help="验证 Studio 内置的眨眼、微笑、闭唇和伸舌序列")
    parser.add_argument("--dental-endpoints", action="store_true", help="逐一回放牙列参数端点与对向挤压组合")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", action="append")
    group.add_argument("--edit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))
