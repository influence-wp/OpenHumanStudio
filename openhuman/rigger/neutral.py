"""One neutral, paired body/head editor for registered MetaCha assets."""
from copy import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ..calibration.checks import fingerprint
from ..calibration.identity import intersection_counter
from ..core.body_extensions import BodySculptExtensions
from ..core.body_model import BodyModel
from ..trainer.train_face import TrainedFacePackage
from .character_editor import CharacterEditor
from .landmark_field import LandmarkField


def _metric(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2).astype(np.float64)
    u, v = b-a, c-a
    normal = np.cross(u, v)
    area = np.linalg.norm(normal, axis=1)
    return (u*u).sum(1), (u*v).sum(1), (v*v).sum(1), normal, area


def marker_surface(head):
    """Only vertex-bound controls transfer. A target may have a different joint classification."""
    return fingerprint(head.vertices, head.faces, head.body_vertex_indices, head.attachment_weights,
                       head.symmetry_vertex_map, head.regions)


def control_signature(folder):
    """Derived dense matrices can differ by a few ULPs across BLAS thread counts."""
    digest = hashlib.sha256()
    for name in ("editor.json", "body_model", "face_package"):
        source = folder / name
        files = [source] if source.is_file() else sorted(source.rglob("*"))
        for path in files:
            if path.is_file() and path.suffix in (".npz", ".json"):
                digest.update(path.relative_to(folder).as_posix().encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class NeutralEditor:
    """The body owns the final mesh. Presets and edits are parameters, never mesh swaps."""

    def __init__(self, directory, *, supplement=None):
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
        controls_file = path / "studio_controls.json"
        if supplement is None and controls_file.is_file():
            supplement = json.loads(controls_file.read_text(encoding="utf8"))
        if supplement:
            if supplement["signature"] != control_signature(path):
                raise ValueError("Studio controls do not match this model")
            h = copy(h)
            h.landmarks = {**h.landmarks, **supplement["markers"]}
        self.markers = LandmarkField(h)
        extended = bool(supplement or self.info.get("extended_controls"))
        self.dimensions = dict(body_raw=self.body.num_raw_controls, body_joint=self.body.num_raw_joint_controls,
                               body_shape=self.body.num_raw_shape_controls, body_global=self.body.num_global_modes,
                               face_pca=sum(len(p.pca_stds) for p in self.face.patches))
        self.count_crossings = intersection_counter(a)
        self._attached = {}
        self.parents = np.array(a.skeleton.parent_indices)
        roots = self.parents < 0
        self.parents[roots] = np.flatnonzero(roots)
        self.inside = self.info.get("inside_joints", [])
        if self.inside:
            from ..calibration.joint_distance import JointDistance
            self.distance = JointDistance(a)
        # Bind offsets are computed once for each conformed identity. Only demonstrably
        # exposed endpoints can follow subsequent soft edits, never a skeleton column.
        rules = self.info.get("bind_joints", {})
        self.bind_ids = [a.skeleton.joint_names.index(name) for name in rules]
        self._bind_reference = {}
        if self.bind_ids:
            self._reg = csr_matrix(self.body.joint_estimator.vertex_joint_matrix[:, self.bind_ids].T)
            self._live = np.flatnonzero(list(rules.values()))
            self._soft_reg = self._reg[self._live]
            modes = self.body.identity_vertex_eval_matrix[:, self.body.num_raw_joint_controls:]
            self._soft_jac = (self._soft_reg @ modes.reshape(a.num_vertices, -1)).reshape(3*len(self._live), modes.shape[1])
        self.controls = {}
        self.mode_mm = {}
        selection = path / "mode_selection.json"
        self.selection = json.loads(selection.read_text(encoding="utf8")) if selection.is_file() else {}
        self.baselines = {}
        self.metrics = {}
        self.limits = {}
        matrix = self.body.identity_vertex_eval_matrix.reshape(a.num_vertices, 3, -1)
        strength = np.sqrt(np.einsum("ijk,ijk->ik", matrix, matrix).max(0, initial=0))
        for region in a.regions:
            name = region.name
            for kind, counts in (("joint", self.body.regional_joint_mode_counts),
                                 ("shape", self.body.regional_mode_counts)):
                indices, stds = ((self.body.skeleton_pca_controls, self.body.regional_joint_stds)
                                 if kind == "joint" else (self.body.shape_pca_controls, self.body.regional_stds))
                for mode in range(counts.get(name, 0)):
                    key = f"{kind}/{name}/{mode}"
                    self.controls[key] = (-3., 3.)
                    self.mode_mm[key] = float(strength[indices[name][mode]] * max(stds[name][mode], 1e-4) * 1000)
        # A translation limit follows head size, independent of the input unit and species.
        step = float(np.ptp(h.vertices, axis=0).max()) * .05
        weights = np.zeros(h.num_vertices + self.face.num_joints)
        for p in self.face.patches:
            weights[p.packed_indices] += p.blend_weights
        for p in self.face.patches:
            mask = p.packed_indices >= self.face.num_joints
            ids = p.packed_indices[mask]
            fade = h.attachment_weights[ids - self.face.num_joints]
            gain = fade * p.blend_weights[mask] / weights[ids].clip(1.e-6)
            modes = p.pca_modes.reshape(len(mask), 3, len(p.pca_stds))[mask]
            peak = (gain[:, None] * np.linalg.norm(modes, axis=1)).max(0, initial=0)
            for mode, std in enumerate(p.pca_stds):
                key = f"face/{p.name}/{mode}"
                self.controls[key] = (-3., 3.)
                self.mode_mm[key] = float(peak[mode]*std*1000)
            self.controls[f"face/{p.name}/scale"] = (-.25, .25)
            for axis in "xyz":
                self.controls[f"face/{p.name}/{axis}"] = (-step, step)
            if extended:
                for axis in ("pitch", "yaw", "roll"):
                    self.controls[f"face/{p.name}/{axis}"] = (-12., 12.)
        if extended and a.character_type == "humanoid" and a.up_axis.upper() == "Y":
            for field in BodySculptExtensions().to_dict():
                group = ("bust" if field.startswith("breast_") else "seat" if field.startswith("glute_")
                         else "alignment" if field.endswith(("_forward", "_height"))
                         else "limbs" if field.startswith(("upperarm_", "forearm_", "thigh_", "calf_", "shin_",
                                                           "ankle_", "knee_", "foot_width", "foot_length"))
                         else "contour" if field.endswith(("_span", "_depth")) or field in ("head_width", "neck_width")
                         else "proportions")
                self.controls[f"sculpt/{group}/{field}"] = (-1., 1.)
        for tag, limit in self.markers.limits.items():
            for axis in "xyz":
                self.controls[f"landmark/{tag}/{axis}"] = (-limit, limit)
        for preset in self.presets:
            editor = self.prepare(preset, {})
            base = self.evaluate(preset, {})
            self.baselines[preset] = base
            self.metrics[preset] = _metric(base["vertices"] / editor.body_state.uniform_scale, a.faces)
            widths = dict(self.controls)
            for name, limits in editor.get_body_variable_ranges().items():
                # An observed identity can lie outside the population's central interval.
                center = float(base["measurements"][name])
                lo, hi = min(center, limits["min"]), max(center, limits["max"])
                if self.specs[name].kind != "semantic":
                    lo, hi = max(.001, center + 1.35*(lo-center)), center + 1.35*(hi-center)
                widths["measure/" + name] = (lo, hi)
            self.limits[preset] = widths
        for preset, changes in self.info.get("bounds", {}).items():
            self.limits[preset].update(changes)
        if supplement and "limits" in supplement:
            limits = supplement["limits"]
            if set(limits) != set(self.presets) or any(not set(row) <= self.limits[p].keys() for p, row in limits.items()):
                raise ValueError("Invalid Studio control layout")
            self.limits = limits
            self.controls = {k: v for k, v in self.controls.items() if k in limits["mean"]}

    def peer(self, key):
        if key.startswith("measure/"):
            return None
        kind, region, mode = key.split("/")
        if kind == "sculpt":
            if not key.endswith(("_l", "_r")):
                return None
            return key[:-1] + ("r" if key.endswith("_l") else "l")
        table = self.markers.peers if kind == "landmark" else self.face_peers if kind == "face" else self.peers
        peer = table.get(region)
        other = f"{kind}/{peer}/{mode}"
        return other if other != key and other in self.controls else None

    def secondary(self, key):
        """Use the same representative for mirrored browser, MCP and offline edits."""
        peer = self.peer(key)
        if not peer:
            return False
        if key.startswith("sculpt/"):
            return key.endswith("_r")
        if key.startswith("landmark/"):
            tag = key.split("/")[1]
            return self.face.archetype.vertices[self.markers.indices[tag], 0] < 0
        return key.split("/")[1].endswith("_r")

    def center(self, preset, key):
        if key.startswith("measure/"):
            return float(self.baselines[preset]["measurements"][key[8:]])
        return 0.

    def _add_local(self, state, example):
        if example and example.get("local_coeffs") is not None:
            gui = self.body.state_to_gui_vector(state)
            gui[self.body.num_global_modes:] += np.asarray(example["local_coeffs"], dtype=np.float32)
            self.body.gui_vector_to_state(state, gui)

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
                if preset not in self._attached or self._attached[preset][0] is not example:
                    base = editor.body_state.clone()
                    self._add_local(base, example)
                    v = self.body.evaluate_fast_interactive(base, False, False)["vertices"]
                    self._attached[preset] = (example, v[self.face.archetype.body_vertex_indices]
                                              - np.asarray(example["head"]["origin"], dtype=np.float32))
                editor._attached_neutral = self._attached[preset][1]
            editor.body_state.uniform_scale = example["scale"]
        return editor

    def prepare(self, preset, values, symmetric=True):
        """Return the solved character, including the body controls fitted with the head attached."""
        editor = self.new_state(preset)
        editor.body_state.symmetric = symmetric
        translations, rotations, offsets, targets, sculpt = {}, {}, {}, {}, {}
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
            elif kind == "sculpt":
                sculpt[mode] = value
                if symmetric and (peer := self.peer(key)):
                    sculpt[peer.rsplit("/", 1)[1]] = value
            elif kind == "landmark":
                offsets.setdefault(region, np.zeros(3, np.float32))["xyz".index(mode)] = value
            elif mode == "scale":
                self.face.scale_gizmo(editor.face_state, region, 1.+value, symmetric)
            elif mode in ("pitch", "yaw", "roll"):
                rotations.setdefault(region, np.zeros(3))[("pitch", "yaw", "roll").index(mode)] = value
            elif mode in ("x", "y", "z"):
                translations.setdefault(region, np.zeros(3))["xyz".index(mode)] = value
            else:
                editor.set_face_patch_slider(region, int(mode), value, symmetric)
        if offsets:
            editor.face_state.vertex_deltas = self.markers.displace(offsets, symmetric)
        for region, degrees in rotations.items():
            editor.set_face_gizmo_rotation(region, degrees, symmetric)
        for region, xyz in translations.items():
            editor.set_face_gizmo_translation(region, xyz, symmetric)
        example = self.presets[preset]
        self._add_local(editor.body_state, example)
        if example and "head" in example:
            fitted = example["head"]
            for i, coeff in enumerate(fitted["coefficients"]):
                editor.face_state.pca_weights[i] += np.asarray(coeff, dtype=np.float32)
                editor.face_state.translations[i] += np.asarray(fitted["translations"][i], dtype=np.float32)
        if targets and any(sculpt.values()):
            self._fit_sculpt_pins(editor, targets, sculpt)
        elif targets:
            editor.set_body_measurement_targets(targets, return_measurements=False)
        elif sculpt:
            editor.set_body_sculpt_extensions(sculpt)
        if self.bind_ids:
            self._bind_offsets(editor, preset, baseline=not values)
        return editor

    def _fit_sculpt_pins(self, editor, targets, sculpt):
        """Map final tape targets back through the post-fit field. Keep the original PCA prior."""
        prior = editor.body_state
        adjusted = targets.copy()
        metric = [k for k in targets if self.specs[k].kind != "semantic"]
        best_error = float("inf")
        for _ in range(4):
            editor.body_state = prior.clone()
            editor.set_body_measurement_targets(adjusted, return_measurements=False)
            editor.set_body_sculpt_extensions(sculpt)
            actual = editor.evaluate_body_fast(False)["measurements"]
            residual = {k: targets[k] - float(actual[k]) for k in metric}
            error = max(map(abs, residual.values()), default=0.)
            if error >= best_error:
                break
            best, best_error = editor.body_state, error
            if error <= .00025:
                break
            for key, delta in residual.items():
                adjusted[key] += delta
        editor.body_state = best
        editor.body_state.measurement_targets = targets.copy()

    def _bind_offsets(self, editor, preset, *, baseline):
        body = self.body
        state = editor.body_state
        if baseline:
            fixed = np.zeros((len(self.bind_ids), 3), dtype=np.float32)
            if self.presets[preset]:
                ref = editor.evaluate_body_fast(False)
                fixed = (self._reg @ ref["vertices"] - ref["world_joints"][self.bind_ids]) / state.uniform_scale
            self._bind_reference[preset] = fixed
        delta = np.zeros((len(self.parents), 3), dtype=np.float32)
        delta[self.bind_ids] = self._bind_reference[preset]
        if len(self._live):
            raw, _ = body.compose_raw_controls_np(state)
            shift = (self._soft_jac @ raw[body.num_raw_joint_controls:]).reshape(-1, 3)
            linked = editor.linked_body_state()
            if linked.vertex_deltas is not None:
                shift += self._soft_reg @ linked.vertex_deltas * linked.vertex_delta_scale
            ids = np.asarray(self.bind_ids)[self._live]
            if baseline:
                self._bind_reference[preset][self._live] -= shift
            else:
                delta[ids] += shift
        state.joint_deltas = delta

    def evaluate(self, preset, values, symmetric=True):
        """Replay the complete state to avoid order dependence and cross-session edits."""
        editor = self.prepare(preset, values, symmetric)
        result = editor.evaluate_body_fast(False)
        result["scale"] = editor.body_state.uniform_scale
        return result

    def quality(self, preset, result, values, *, distances=None):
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
        joints = result["world_joints"]
        base = self.baselines[preset]["world_joints"]
        current = joints - joints[self.parents]
        neutral = base - base[self.parents]
        flipped = (np.sum(current*neutral, axis=1) <= 0) & (np.linalg.norm(neutral, axis=1) > 1.e-6)
        outside = 0.
        if self.inside:
            if distances is None:
                distances = self.distance(v, result["world_joints"])
            outside = max(0., float(distances[self.inside].max()))
        return dict(reversed=int((dot <= 0).sum()), crossings=self.count_crossings(v),
                    outside_mm=outside, inverted_bones=int(flipped.sum()),
                    min_cos=float(dot.min()), min_stretch=float(lower.min()), max_stretch=float(upper.max()),
                    max_error_mm=error, semantic_error=semantic)

    @staticmethod
    def valid(q):
        return (q["reversed"] == 0 and q["crossings"] == 0 and q["min_cos"] > .1
                and q["min_stretch"] >= .3 and q["max_stretch"] <= 3.
                and q.get("outside_mm", 0.) <= .001 and not q.get("inverted_bones", 0)
                and q["max_error_mm"] <= 1. and q["semantic_error"] <= .002)
