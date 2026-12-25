"""Project registered identities using only trained coefficients, for presets and validation."""
import numpy as np


def project_body(model, head, vertices, joints, fit_local):
    """Fit symmetric global and local controls to skin and core joints in the same frame."""
    sk = model.archetype.skeleton
    up = 1 if model.archetype.up_axis.upper() == "Y" else 2
    residual = (vertices - model.mean_vertices.detach().cpu().numpy()).reshape(len(vertices), -1)
    # Center each column to remove the floor offset already included by the decoder.
    center = residual[:, up::3].mean(1, keepdims=True)
    residual[:, up::3] -= center
    if not fit_local:
        # When the global subspace already captures the training distribution, avoid
        # fitting independent regional offsets to registration noise.
        k = model.num_global_modes
        basis = (model.identity_vertex_eval_matrix @ model.gui_to_raw_full[:, :k]).astype(float)
        basis[up::3] -= basis[up::3].mean(0)
        gui = np.zeros((len(vertices), k + model.num_raw_controls), dtype=np.float32)
        gui[:, :k] = np.linalg.solve(basis.T @ basis + 1e-6*np.eye(k), basis.T @ residual.T).T
        return gui

    basis = model.symmetric_vertex_eval_matrix.astype(float)
    basis[up::3] -= basis[up::3].mean(0)
    # The attached face independently explains this share of each vertex.
    ids = (head.body_vertex_indices[:, None]*3 + np.arange(3)).ravel()
    w = np.repeat(1 - head.attachment_weights, 3)
    basis[ids] *= w[:, None]
    residual[:, ids] *= w
    normal, rhs = basis.T @ basis, basis.T @ residual.T
    if joints is not None and model.num_raw_joint_controls:
        count = model.num_raw_joint_controls
        delta = model.identity_joint_eval_matrix.reshape(-1, 3, count).copy()
        # Use the skin's vertical mean for both observations, retaining their relative alignment.
        delta[:, up] -= model.identity_vertex_eval_matrix[up::3, :count].mean(0)
        core = sk.core_joint_indices
        jac = delta[core].reshape(-1, count) @ (model.gui_to_raw_full[:count] @ model.sym_to_gui_matrix)
        target = joints[:, core] - model._bind_world_np[core]
        target[:, :, up] -= center
        normal += jac.T @ jac
        rhs += jac.T @ target.reshape(len(vertices), -1).T
    solution = np.linalg.solve(normal + 1e-4*np.eye(len(normal)), rhs)
    return (model.sym_to_gui_matrix @ solution).T.astype(np.float32)


def project_head(pm, body_arch, vertices, joints, *, counter=None):
    """Fit local patch translations and coefficients in the training metric."""
    a = pm.archetype
    js = [body_arch.skeleton.joint_names.index(n) for n in a.skeleton.joint_names]
    packed = np.vstack([joints[js], vertices[a.body_vertex_indices]]) - joints[js[0]]
    weights = np.zeros(len(packed))
    for p in pm.patches:
        weights[p.packed_indices] += p.blend_weights
    st = pm.create_state()
    for i, p in enumerate(pm.patches):
        w = p.blend_weights / weights[p.packed_indices]
        xyz = packed[p.packed_indices]
        center = np.average(xyz, axis=0, weights=w)
        st.translations[i] = (center - p.center_of_gravity).astype(np.float32)
        y = (xyz - center - p.base_points).ravel()
        mat = p.pca_modes.astype(float)
        lhs = mat.T * np.repeat(w, 3)
        st.pca_weights[i] = np.linalg.solve(lhs @ mat + 1e-9*np.eye(mat.shape[1]), lhs @ y).astype(np.float32)
    touched = _refit_contacts(pm, st, weights, packed[pm.num_joints:], counter)
    return dict(contact_vertices=touched, origin=joints[js[0]].tolist(), coefficients=[x.tolist() for x in st.pca_weights],
                translations=[x.tolist() for x in st.translations])


def _refit_contacts(pm, state, weights, target, counter):
    """Reproject only intersecting identities, using the *blended* retained basis."""
    from ..calibration.geometry import crossings
    from ..calibration.identity import eye_components, separate_contacts

    _, u = pm.evaluate_state(state)
    if counter is not None and not counter(u):
        return 0
    arch = pm.archetype
    eyes = eye_components(arch)
    hits = separate_contacts(crossings(u, arch.faces), eyes)
    if not hits:
        return 0
    # D maps all patch translations and scores to the shared vertex coordinates.
    ends = np.cumsum([0] + [3 + len(c) for c in state.pca_weights])
    D = np.zeros((len(u), 3, ends[-1]))
    for p, start, end in zip(pm.patches, ends, ends[1:]):
        valid = p.packed_indices >= pm.num_joints
        ids = p.packed_indices[valid]
        gain = (p.blend_weights[valid] / weights[ids])[:, None, None]
        D[ids-pm.num_joints, :, start:start+3] = np.eye(3) * gain
        modes = p.pca_modes.reshape(len(valid), 3, end-start-3)
        D[ids-pm.num_joints, :, start+3:end] = modes[valid] * gain
    D = D.reshape(-1, ends[-1])
    residual = (target-u).ravel().astype(float)
    normal, rhs = D.T @ D + np.eye(D.shape[1]), D.T @ residual
    contact = np.zeros(len(u), bool)
    # Penalize position error at contacts, retaining the whole-head fit and a ridge on the update.
    for gain in (10, 100, 1000):
        contact[arch.faces[np.asarray(hits)]] = True
        rows = contact.repeat(3)
        local = D[rows]
        delta = np.linalg.solve(normal + gain*(local.T @ local), rhs + gain*(local.T @ residual[rows]))
        candidate = u + (D @ delta).reshape(-1, 3)
        hits = separate_contacts(crossings(candidate, arch.faces), eyes)
        if not hits:
            for i, (start, end) in enumerate(zip(ends, ends[1:])):
                state.translations[i] += delta[start:start+3]
                state.pca_weights[i] += delta[start+3:end]
            break
    return int(contact.sum())


def reconstructed(editor, dataset):
    """Project each sample without feeding any target joint positions to the bind estimator."""
    from ..calibration.identity import intersection_counter

    model, head = editor.body, editor.face
    counter = intersection_counter(head.archetype)
    local = editor.info.get("fit_local", False)
    controls = project_body(model, head.archetype, dataset.neutral_vertices_array(),
                            dataset.world_joints_array(), local)
    k = model.num_global_modes
    for sample, gui in zip(dataset.samples, controls):
        face = project_head(head, model.archetype, sample.neutral_vertices, sample.world_joints, counter=counter)
        editor.presets["_reconstruction"] = dict(scale=1., global_coeffs=gui[:k], head=face,
                                                  local_coeffs=gui[k:] if local else None)
        yield sample, editor.evaluate("_reconstruction", {}), face
    editor.presets.pop("_reconstruction", None)


def fit_bindings(editor, dataset):
    """Compare FK and local volume estimates on training identities, then probe soft edits."""
    from scipy.sparse import csr_matrix
    from ..calibration.joint_distance import JointDistance

    body = editor.body
    arch = body.archetype
    sk = arch.skeleton
    try:
        distance = JointDistance(arch)
    except ValueError:
        return {}, []  # Open shells have no unambiguous inside.
    base = editor.baselines["mean"]
    rest = distance(base["vertices"], base["world_joints"])
    inside = [int(i) for i in sk.core_joint_indices + sk.dependent_joint_indices if rest[i] <= .001]
    if any(s.world_joints is None for s in dataset.samples):
        return {}, inside

    reg = csr_matrix(body.joint_estimator.vertex_joint_matrix.T)
    raw, volume = [], []
    for sample, result, _ in reconstructed(editor, dataset):
        raw.append(result["world_joints"] - sample.world_joints)
        volume.append(reg @ result["vertices"] - sample.world_joints)

    def rms(values):
        return np.sqrt(np.mean(np.sum(np.square(values), axis=2), axis=0))*1000

    raw, volume = rms(raw), rms(volume)
    # Rebind only on declared branches or reliable terminal chains. Never change a
    # proximal joint because a single extreme edit escaped the body.
    roots = editor.info.get("conform_roots", [])
    branch = {sk.joint_names.index(n) for n in roots}
    for i, parent in enumerate(sk.parent_indices):
        if parent in branch:
            branch.add(i)
    core = set(sk.core_joint_indices)
    selected = {i for i in core if i and volume[i] < raw[i]}
    for i in reversed(range(sk.num_joints)):
        if i in core and i not in selected:
            parent = sk.parent_indices[i]
            while parent >= 0 and parent not in core:
                parent = sk.parent_indices[parent]
            selected.discard(parent)
    ids = sorted(i for i in selected if i in branch or 2*volume[i] < raw[i])
    if not ids:
        return {}, inside

    # A live correction must actually reduce escapes under shape-only edits.
    failures = np.zeros((2, len(ids)), dtype=int)
    reg = reg[ids]
    for preset, neutral in editor.baselines.items():
        v0, j0 = neutral["vertices"], neutral["world_joints"]
        fixed = reg @ v0 - j0[ids] if preset != "mean" else np.zeros_like(j0[ids])
        for key, bounds in editor.controls.items():
            if editor.secondary(key) or not key.startswith(("shape/", "face/", "landmark/")):
                continue
            for value in bounds:
                result = editor.evaluate(preset, {key: value}, not key.endswith("/x"))
                v, j = result["vertices"], result["world_joints"].copy()
                j[ids] += fixed
                failures[0] += distance(v, j)[ids] > .001
                j[ids] = reg @ v if preset != "mean" else j0[ids] + reg @ (v-v0)
                failures[1] += distance(v, j)[ids] > .001
    return {sk.joint_names[i]: dict(structural_mm=float(raw[i]), volume_mm=float(volume[i]),
                                    fixed_outside=int(a), follow_outside=int(b), follow_shape=bool(b < a))
            for i, (a, b) in zip(ids, failures.T)}, inside


def presets(model, head, dataset, registration, fit_local):
    """Representative identities stay editable in the same parameter space as the mean."""
    selected = {}
    if model.archetype.name == "metacha_smal":
        families = ("big_cats", "dogs", "horses", "cows", "hippos")
        selected = {s.sample_id: s for s in dataset.samples if s.sample_id in families}
    elif model.archetype.name == "metacha_anny":
        styles = {"female": (.05, .55, .5, .5), "male": (.95, .55, .5, .5),
                  "athletic": (.75, .55, .94, .45), "full": (.45, .64, .35, .9),
                  "slender": (.4, .57, .25, .12)}
        for label, target in styles.items():
            def distance(row):
                attr = row.semantic_attributes
                return sum((attr[k]-t)**2 for k, t in zip(("gender", "age", "muscle", "weight"), target))
            selected[label] = min(dataset.samples, key=distance)
    if not selected:
        return {}
    coeffs = project_body(model, head.archetype, np.stack([s.neutral_vertices for s in selected.values()]),
                          np.stack([s.world_joints for s in selected.values()]), fit_local)
    k = model.num_global_modes
    rows = registration["registrations"]
    return {name: dict(sample=s.sample_id, scale=rows[s.sample_id]["scale"],
                       global_coeffs=c[:k].tolist(), local_coeffs=c[k:].tolist() if fit_local else None,
                       head=project_head(head, model.archetype, s.neutral_vertices, s.world_joints))
            for (name, s), c in zip(selected.items(), coeffs)}
