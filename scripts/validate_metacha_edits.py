"""Offline Studio control sweeps. Never publish trial parameters to the user's live document."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from openhuman.calibration.controls import reversed_on_mirror
from openhuman.calibration.joint_distance import JointDistance
from openhuman.rigger.neutral import NeutralEditor
from openhuman.studio_app.metacha import NeutralEdit, check_request, fit_gesture
from scripts.check_metacha_regression import named_endpoints


def controls(editor, preset, linked):
    for key in editor.limits[preset]:
        if linked and (editor.secondary(key) or reversed_on_mirror(key) and not editor.peer(key)):
            continue
        yield key


def target(editor, preset, key, amount):
    center = editor.center(preset, key)
    end = editor.limits[preset][key][int(amount > 0)]
    return center + (end - center) * abs(amount)


def singles(editor, levels):
    for preset in editor.limits:
        yield preset, True, {}, 0.
        for key in editor.limits[preset]:
            peer = editor.peer(key)
            for linked in ([False, True] if peer else [not reversed_on_mirror(key)]):
                if linked and editor.secondary(key):
                    continue
                for level in levels:
                    for signed in (-level, level):
                        value = target(editor, preset, key, signed)
                        if abs(value - editor.center(preset, key)) > 1e-8:
                            yield preset, linked, {key: value}, level


def mix(editor, preset, keys, amounts):
    values = {}
    for key, amount in zip(keys, amounts):
        value = target(editor, preset, key, amount)
        if value == editor.center(preset, key):
            value = target(editor, preset, key, -amount)
        values[key] = value
    size = "measure/" + str(editor.size)
    if size in values:
        factor = values[size] / editor.center(preset, size)
        for key in values:
            if key != size and key.startswith("measure/") and editor.specs[key[8:]].kind != "semantic":
                values[key] *= factor
    return values


def pairs(editor, levels, seed):
    """Every unordered pair of independent controls. Alternate the test direction across levels."""
    keys = list(controls(editor, "mean", False))
    rng = np.random.default_rng(seed)
    for pair in combinations(keys, 2):
        signs = rng.choice([-1., 1.], size=2)
        for i, level in enumerate(levels):
            yield "mean", False, mix(editor, "mean", pair, signs*level*(-1)**i), level


def mixed(editor, levels, seed):
    """Include every exposed control in a cross-domain edit at each intensity and preset."""
    rng = np.random.default_rng(seed)
    for preset in editor.limits:
        for linked in (False, True):
            keys = list(controls(editor, preset, linked))
            groups = {kind: [k for k in keys if k.startswith(kind+"/")] for kind in ("joint", "shape", "face", "landmark", "measure")}
            for level in levels:
                # Use each control as a required member once. No silent overwrites.
                for required in keys:
                    batch = [required]
                    for kind, count in (("joint", 1), ("shape", 1), ("face", 2), ("landmark", 1), ("measure", 2)):
                        pool = [k for k in groups[kind] if k != required]
                        count -= int(required in groups[kind])
                        batch.extend(rng.choice(pool, min(len(pool), count), replace=False).tolist())
                    values = mix(editor, preset, batch, rng.choice([-level, level], len(batch)))
                    yield preset, linked, values, level


class Audit:
    def __init__(self, editor):
        self.editor = editor
        arch, head = editor.body.archetype, editor.face.archetype
        sk = arch.skeleton
        self.distance = editor.distance if editor.inside else JointDistance(arch)
        self.names = sk.joint_names
        self.inside = np.asarray(sk.core_joint_indices + sk.dependent_joint_indices)
        estimator = editor.body.joint_estimator
        anchors = dict(sk.surface_joint_vertex_map)
        self.anchor = list(anchors)
        self.vertex = list(anchors.values())
        self.dep = [i for i in sk.dependent_joint_indices if "_null" not in sk.joint_names[i]
                    and np.any(np.delete(estimator.joint_joint_matrix[:, i], i))]
        self.map = estimator.joint_joint_matrix[:, self.dep].T
        self.offsets = editor.body.follower_offsets[self.dep]
        self.outside = np.ones(arch.num_vertices, bool)
        self.outside[head.body_vertex_indices[head.attachment_weights > 0]] = False
        self.parent = np.array(sk.parent_indices)
        self.parent[self.parent < 0] = np.flatnonzero(self.parent < 0)
        self.core = np.asarray(sk.core_joint_indices, dtype=int)
        follow = editor.info.get("bind_joints", {})
        self.locked = [i for i in self.core if not follow.get(self.names[i])]
        self.start = {p: self.joint_raw(editor.prepare(p, {}).body_state) for p in editor.presets}

    def joint_raw(self, state):
        model = self.editor.body
        return model.compose_raw_controls_np(state)[0][:model.num_raw_joint_controls]

    def response_error(self, preset, state, joints, keys):
        # Subtract the common grounding translation. Soft edits may only move
        # qualified endpoints. A pure bone edit must follow FK at every core joint.
        ids = self.core if all(k.startswith("joint/") for k in keys) else self.locked
        baseline = self.editor.baselines[preset]
        step = self.joint_raw(state) - self.start[preset]
        shift = self.editor.body.identity_joint_eval_matrix @ step
        actual = joints / state.uniform_scale - baseline["world_joints"] / baseline["scale"]
        drift = actual - shift.reshape(-1, 3)
        return float(np.linalg.norm(drift[ids]-drift[0], axis=1).max(initial=0) * 1000)

    @lru_cache(maxsize=32)
    def body_only(self, preset, linked, items):
        if not items:
            return self.editor.baselines[preset]["vertices"]
        return self.editor.evaluate(preset, dict(items), linked)["vertices"]

    def check(self, preset, linked, values, level, matrices=False):
        editor = self.editor
        try:
            check_request(editor, NeutralEdit(preset=preset, symmetric=linked, values=values))
        except HTTPException as exc:
            return dict(preset=preset, symmetric=linked, values=values, level=level,
                        flags=["request"], rejected=exc.detail)
        character = editor.prepare(preset, values, linked)
        res = character.evaluate_body_fast(False)
        res["scale"] = character.body_state.uniform_scale
        j, v = res["world_joints"], res["vertices"]
        baseline = editor.baselines[preset]
        distance = self.distance(v, j)
        q = editor.quality(preset, res, values, distances=distance)
        worst = int(self.inside[np.argmax(distance[self.inside])])
        anchors = np.linalg.norm(j[self.anchor] - v[self.vertex], axis=1)
        expected = self.map @ j + self.offsets * res["scale"]
        dependencies = np.linalg.norm(j[self.dep] - expected, axis=1)
        body = tuple((k, x) for k, x in values.items() if not k.startswith(("face/", "landmark/")))
        leak = 0.
        if len(body) < len(values):
            # A head measurement can legitimately refit the rest of the body. Compare the
            # exact same solved body without the face offsets, not a different constraint solve.
            if any(k.startswith("measure/") for k, _ in body):
                plain = editor.body.evaluate_fast_interactive(character.body_state, False, False)["vertices"]
            else:
                plain = self.body_only(preset, linked, body)
            leak = float(np.linalg.norm((v-plain)[self.outside], axis=1).max(initial=0) * 1000)
        j0 = baseline["world_joints"]
        bones, initial = j-j[self.parent], j0-j0[self.parent]
        lengths = np.linalg.norm(initial, axis=1)
        original = lengths > 1.e-6
        invalid = np.where(original & ((bones * initial).sum(1) <= 0))[0]
        stats = dict(outside_mm=max(0., float(distance[worst])), nearest_joint=self.names[worst],
                     anchor_mm=float(anchors.max(initial=0)*1000), dependent_mm=float(dependencies.max(initial=0)*1000),
                     face_leak_mm=leak, inverted=[self.names[i] for i in invalid])
        flags = []
        stats["core_response_mm"] = self.response_error(preset, character.body_state, j, values)
        if stats["core_response_mm"] > .001:
            flags.append("response")
        if q["max_error_mm"] > 1 or q["semantic_error"] > .002:
            flags.append("solver")
        if not editor.valid(dict(q, outside_mm=0., inverted_bones=0, max_error_mm=0., semantic_error=0.)):
            flags.append("geometry")
        stats["motion_mm"] = float(np.linalg.norm(v-baseline["vertices"], axis=1).max()*1000)
        if matrices:
            full = character.evaluate_body(False)
            weights = full["skin_weights"]
            stats["matrix_mm"] = float(np.linalg.norm(full["world_matrices"][:, :3, 3] - j, axis=1).max()*1000)
            stats["mesh_mm"] = float(np.linalg.norm(full["vertices"] - v, axis=1).max()*1000)
            stats["weight_error"] = float(np.abs(weights.sum(1)-1).max())
            if (max(stats["matrix_mm"], stats["mesh_mm"]) > .01
                    or stats["weight_error"] > 1.e-5 or weights.min() < -1.e-6):
                flags.append("matrices")
        if stats["outside_mm"] > .001:
            flags.append("outside")
        if max(stats["anchor_mm"], stats["dependent_mm"], leak) > .001:
            flags.append("binding")
        if len(invalid):
            flags.append("bone")
        return dict(preset=preset, symmetric=linked, values=values, level=level, flags=flags, **{**q, **stats})


def replay(path, failures_only):
    with path.open(encoding="utf8") as stream:
        rows = json.load(stream) if path.suffix == ".json" else map(json.loads, stream)
        for row in rows:
            if not failures_only or row.get("flags") or not row.get("valid", True):
                yield row["preset"], row["symmetric"], row["values"], row.get("level", row.get("intensity"))


def sampled_pairs(editor, levels, seed):
    """Each axis is exercised against a local neighbour and a different control family."""
    rng = np.random.default_rng(seed)
    for linked in (False, True):
        keys = list(controls(editor, "mean", linked))
        buckets = {}
        for key in keys:
            family, group = key.split("/", 1)
            group = editor.specs[group].category if family == "measure" else group.partition("/")[0].partition(".")[0]
            buckets.setdefault(group, []).append(key)
        for bucket in buckets.values():
            order = rng.permutation(bucket).tolist()
            for i, key in enumerate(order):
                partner = order[(i+1) % len(order)]
                remote = key
                for _ in range(len(keys)):
                    remote = keys[rng.integers(len(keys))]
                    if remote.partition("/")[0] != key.partition("/")[0]:
                        break
                for other in (partner, remote):
                    if key == other:
                        continue
                    for level in levels:
                        pair = mix(editor, "mean", (key, other), rng.choice([-level, level], 2))
                        yield "mean", linked, pair, level


def adapt(audit, row):
    """Replay a rejected batch as one Studio gesture from the same unedited preset."""
    editor = audit.editor
    preset, linked, target = row["preset"], row["symmetric"], row["values"]
    previous = NeutralEdit(preset=preset, symmetric=linked)
    request = previous.model_copy(update={"values": target})
    if preset not in editor.baselines:
        return row
    base = editor.baselines[preset]
    try:
        accepted, _, meta = fit_gesture(editor, request, previous, base, {"measures": base["measurements"]})
    except HTTPException as exc:
        row["rejected"] = exc.detail
        return row
    if not meta.get("fraction"):
        return row
    applied = audit.check(preset, linked, accepted.values, row["level"], matrices=True)
    return dict(applied, requested=target, requested_flags=row["flags"], fraction=meta["fraction"])


def run(root, suite, levels, seed, out, source=None, failures_only=False, presets=None,
        matrices_every=0, shard=0, shards=1, fit=False):
    editor = NeutralEditor(root / "models")
    audit = Audit(editor)
    if suite == "singles":
        cases = singles(editor, levels)
    elif suite == "pairs":
        cases = pairs(editor, levels, seed)
    elif suite == "sampled":
        cases = sampled_pairs(editor, levels, seed)
    elif suite == "regression":
        cases = named_endpoints(source)
    elif suite == "replay":
        cases = replay(source, failures_only)
    else:
        cases = mixed(editor, levels, seed)
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf8") as f:
        for index, case in enumerate(cases):
            if index % shards != shard or (presets and case[0] not in presets):
                continue
            row = audit.check(*case, matrices=bool(matrices_every and counts["tested"] % matrices_every == 0))
            if fit and row["flags"]:
                row = adapt(audit, row)
                counts["adjusted"] += int("fraction" in row)
            counts.update(["tested", *row["flags"]])
            if not row["flags"]:
                counts["passed"] += 1
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            if counts["tested"] % 500 == 0:
                f.flush()
                print(root.name, suite, dict(counts), flush=True)
    print(root.name, suite, dict(counts), out)
    return not counts["tested"] or counts["tested"] != counts["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--suite", choices=["singles", "pairs", "sampled", "mixed", "replay", "regression"], required=True)
    parser.add_argument("--levels", type=float, nargs="+")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fit", action="store_true", help="Verify reachability and log the accepted fraction")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--failures-only", action="store_true")
    parser.add_argument("--presets", nargs="+")
    parser.add_argument("--matrices-every", type=int, default=0, help="Compare full bind matrices every N cases")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.matrices_every < 0:
        parser.error("Invalid shard or matrix sampling interval")
    suffix = f"-{args.shard}" if args.shards > 1 else ""
    out = args.out or args.root/"qa"/(args.suite+suffix+".jsonl")
    if args.suite in ("replay", "regression") and (not args.source or out.resolve() == args.source.resolve()):
        parser.error("Provide --source distinct from --out")
    if args.suite == "regression" and (args.fit or args.failures_only):
        parser.error("Regression must replay accepted targets without fitting")
    levels = args.levels or ([.5] if args.suite == "pairs" else [.25, .5, .75, 1.])
    if not all(0 < v <= 1 for v in levels):
        parser.error("levels must be in (0, 1]")
    raise SystemExit(int(run(args.root, args.suite, levels, args.seed, out,
                             args.source, args.failures_only, args.presets, args.matrices_every,
                             args.shard, args.shards, args.fit)))
