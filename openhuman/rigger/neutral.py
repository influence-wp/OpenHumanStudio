"""One neutral, paired body/head editor for registered MetaCha assets."""
from copy import copy
import json
from pathlib import Path

import numpy as np

from ..calibration.identity import intersection_counter
from ..core.body_model import BodyModel
from ..trainer.train_face import TrainedFacePackage
from .character_editor import CharacterEditor


def _metric(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2).astype(np.float64)
    u, v = b-a, c-a
    normal = np.cross(u, v)
    area = np.linalg.norm(normal, axis=1)
    return (u*u).sum(1), (u*v).sum(1), (v*v).sum(1), normal, area


class NeutralEditor:
    """The body owns the final mesh. Presets and edits are parameters, never mesh swaps."""

    def __init__(self, directory):
        path = Path(directory)
        self.info = json.loads((path / "editor.json").read_text(encoding="utf8"))
        self.body = BodyModel.load(path / "body_model")
        package = TrainedFacePackage.load(path / "face_package")
        self.face = package.patch_model
        self.template = CharacterEditor(self.body, package)
        if self.template._attachment is None:
            raise ValueError("This editor requires an attached head")
        a, h = self.body.archetype, self.face.archetype
        self.size = a.scale_measurement
        self.specs = {m.name: m for m in a.measurements}
        self.presets = {"mean": None, **self.info["presets"]}
        self.peers = {r.name: r.symmetric_partner for r in a.regions}
        self.face_peers = {r.name: r.symmetric_partner for r in h.regions}
        self.count_crossings = intersection_counter(a)
        self.controls = {}
        self.baselines = {}
        self.metrics = {}
        self.limits = {}
        for region in a.regions:
            name = region.name
            for kind, counts in (("joint", self.body.regional_joint_mode_counts),
                                 ("shape", self.body.regional_mode_counts)):
                for mode in range(min(3, counts.get(name, 0))):
                    self.controls[f"{kind}/{name}/{mode}"] = (-1.5, 1.5)
        # A translation limit follows head size, independent of the input unit and species.
        step = float(np.ptp(h.vertices, axis=0).max()) * .02
        for p in self.face.patches:
            for mode in range(min(3, len(p.pca_stds))):
                self.controls[f"face/{p.name}/{mode}"] = (-1.5, 1.5)
            self.controls[f"face/{p.name}/scale"] = (-.12, .12)
            for axis in "xyz":
                self.controls[f"face/{p.name}/{axis}"] = (-step, step)
        for preset in self.presets:
            editor = self.new_state(preset)
            base = self.evaluate(preset, {})
            self.baselines[preset] = base
            self.metrics[preset] = _metric(base["vertices"] / editor.body_state.uniform_scale, a.faces)
            widths = dict(self.controls)
            for name, limits in editor.get_body_variable_ranges().items():
                # An observed identity can lie outside the population's central interval.
                center = float(base["measurements"][name])
                widths["measure/" + name] = (min(center, limits["min"]), max(center, limits["max"]))
            self.limits[preset] = widths
        for preset, changes in self.info.get("bounds", {}).items():
            self.limits[preset].update(changes)

    def peer(self, key):
        if key.startswith("measure/"):
            return None
        kind, region, mode = key.split("/")
        peer = (self.face_peers if kind == "face" else self.peers).get(region)
        other = f"{kind}/{peer}/{mode}"
        return other if other != key and other in self.controls else None

    def center(self, preset, key):
        if key.startswith("measure/"):
            return float(self.baselines[preset]["measurements"][key[8:]])
        return 0.

    def new_state(self, preset):
        editor = copy(self.template)
        editor.body_state = self.body.create_state()
        editor.face_state = self.face.create_state()
        example = self.presets[preset]
        if example:
            editor.body_state.global_coeffs = np.asarray(example["global_coeffs"], dtype=np.float32)
            if "head" in example:
                # Express the unedited body in the fitted head frame. Later body changes
                # still propagate, while the identity itself is never added twice.
                v = self.body.evaluate_fast_interactive(editor.body_state, False, False)["vertices"]
                editor._attached_neutral = (v[self.face.archetype.body_vertex_indices]
                                            - np.asarray(example["head"]["origin"], dtype=np.float32))
            editor.body_state.uniform_scale = example["scale"]
        return editor

    def evaluate(self, preset, values, symmetric=True):
        """Replay the complete state to avoid order dependence and cross-session edits."""
        editor = self.new_state(preset)
        editor.body_state.symmetric = symmetric
        translations, targets = {}, {}
        for key, value in values.items():
            if key not in self.limits[preset] or not np.isfinite(value):
                raise ValueError(f"Invalid control {key}")
            kind, field = key.split("/", 1)
            if kind == "measure":
                targets[field] = value
                continue
            region, mode = field.split("/")
            if kind == "joint":
                editor.set_body_regional_joint_slider(region, int(mode), value, symmetric)
            elif kind == "shape":
                editor.set_body_regional_slider(region, int(mode), value, symmetric)
            elif mode == "scale":
                self.face.scale_gizmo(editor.face_state, region, 1.+value, symmetric)
            elif mode in ("x", "y", "z"):
                translations.setdefault(region, np.zeros(3))["xyz".index(mode)] = value
            else:
                editor.set_face_patch_slider(region, int(mode), value, symmetric)
        for region, xyz in translations.items():
            editor.set_face_gizmo_translation(region, xyz, symmetric)
        example = self.presets[preset]
        if example and "head" in example:
            fitted = example["head"]
            for i, coeff in enumerate(fitted["coefficients"]):
                editor.face_state.pca_weights[i] += np.asarray(coeff, dtype=np.float32)
                editor.face_state.translations[i] += np.asarray(fitted["translations"][i], dtype=np.float32)
        if targets:
            editor.set_body_measurement_targets(targets, return_measurements=False)
        result = editor.evaluate_body_fast(False)
        result["scale"] = editor.body_state.uniform_scale
        return result

    def quality(self, preset, result, values):
        """Principal stretches from the two surface metrics, excluding uniform size."""
        v = result["vertices"]
        if not np.isfinite(v).all() or not np.isfinite(result["world_joints"]).all():
            raise ValueError("Non-finite mesh")
        a, b, c, n, area = self.metrics[preset]
        x, y, z, normal, size = _metric(v/result["scale"], self.body.archetype.faces)
        ratio = size / area
        trace = (a*z + c*x - 2*b*y) / area**2
        upper = np.sqrt(.5*trace + np.sqrt(np.maximum(.25*trace**2 - ratio**2, 0)))
        lower = ratio / np.maximum(upper, 1.e-12)
        dot = (n*normal).sum(1) / np.maximum(area * size, 1.e-24)
        error, semantic = 0., 0.
        for key, target in values.items():
            if key.startswith("measure/"):
                name = key[8:]
                delta = abs(float(result["measurements"][name]) - target)
                if self.specs[name].kind == "semantic":
                    semantic = max(semantic, delta)
                else:
                    error = max(error, delta * 1000)
        return dict(reversed=int((dot <= 0).sum()), crossings=self.count_crossings(v),
                    min_cos=float(dot.min()), min_stretch=float(lower.min()), max_stretch=float(upper.max()),
                    max_error_mm=error, semantic_error=semantic)

    @staticmethod
    def valid(q):
        return (q["reversed"] == 0 and q["crossings"] == 0 and q["min_cos"] > .1
                and q["min_stretch"] >= .3 and q["max_stretch"] <= 3.
                and q["max_error_mm"] <= 1. and q["semantic_error"] <= .002)
