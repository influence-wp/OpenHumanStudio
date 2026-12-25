"""Check contacts in a registered mouth independently of the body solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from openhuman.calibration.controls import reversed_on_mirror
from openhuman.calibration.oral import MouthContacts
from openhuman.core.teeth import registered_mouth
from openhuman.rigger.neutral import NeutralEditor
from openhuman.studio_app.appearance import appearance_fields, dental_meshes


def facial_edits(model, preset, mixed):
    limits = model.limits[preset]
    groups = []
    for region in ("mouth_upper", "mouth_lower", "jaw_chin"):
        for prefix in (f"face/{region}/", f"landmark/{region}."):
            keys = [k for k in limits if k.startswith(prefix) and not model.secondary(k)]
            if not keys:
                continue
            groups.append(keys)
            for key in keys:
                for bound in limits[key]:
                    if bound:
                        yield key+"="+str(bound), {key: bound}, {}
    rng = np.random.default_rng(321)
    for label, props in mixed:
        # Vary one regional and one detail handle per part together with the bite.
        values = {k: rng.uniform(*limits[k]) * .5 for k in (str(rng.choice(g)) for g in groups)}
        yield "face/"+label, values, props


def dental_endpoints(model):
    for section, key, spec in appearance_fields(model):
        if section == "teeth" and not key.startswith("enamel/"):
            for value in (spec["min"], spec["max"]):
                if value != spec["default"]:
                    yield key+"="+str(value), {key: value}


def opposing_bite():
    return "opposing", {"crown/tooth_length": 1., "crown/polycanine": 1.,
                        "bite/upper_shift": -1., "bite/lower_shift": 1., "bite/overbite": 1.}


def inspect(model, endpoints=False, mixed=0, facial=False):
    if not registered_mouth(model.body.archetype):
        raise ValueError("模型没有匹配的口腔资产")
    cases = [("rest", {})]
    if endpoints:
        cases.extend(dental_endpoints(model))
    if mixed:
        cases.append(opposing_bite())
        rng = np.random.default_rng(123)
        for i in range(mixed):
            case = {key: rng.uniform(spec["min"], spec["max"])
                    for group, key, spec in appearance_fields(model)
                    if group == "teeth" and not key.startswith("enamel/")}
            cases.append((f"mixed{i}", case))
    contacts = MouthContacts(model.body.archetype)
    result = {}
    for preset in model.presets:
        trials = [(label, {}, props) for label, props in cases]
        if facial:
            trials.extend(facial_edits(model, preset, cases[-mixed:] if mixed else []))
        for label, edits, controls in trials:
            symmetric = not any(reversed_on_mirror(k) and not model.peer(k) for k in edits)
            state = model.evaluate(preset, edits, symmetric) if edits else model.baselines[preset]
            vertices = state["vertices"]
            _, teeth, _ = next(dental_meshes(model, vertices, controls))
            result[preset+"/"+label] = contacts(vertices, teeth)
            if result[preset+"/"+label]:
                print(preset, label, result[preset+"/"+label], flush=True)
        print(preset, len(trials), "cases", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--endpoints", action="store_true")
    parser.add_argument("--mixed", type=int, default=0, help="同时测试反向推挤牙弓和指定数量的随机组合")
    parser.add_argument("--facial", action="store_true", help="检查嘴唇、下巴分区和标志点端点，随 --mixed 联合测试")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = inspect(NeutralEditor(args.models), args.endpoints, args.mixed, args.facial)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(len(results), "checked,", sum(bool(v) for v in results.values()), "failed")
    raise SystemExit(int(any(results.values())))
