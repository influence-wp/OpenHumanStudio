"""Project registered identities using only trained coefficients, for presets and validation."""
import numpy as np


def project_body(model, vertices):
    """Least-squares inverse of the coupled decoder, modulo uniform floor translation."""
    basis = (model.identity_vertex_eval_matrix @ model.gui_to_raw_full[:, :model.num_global_modes]).astype(float)
    basis[1::3] -= basis[1::3].mean(0)
    residual = (vertices - model.mean_vertices.detach().cpu().numpy()).reshape(len(vertices), -1)
    residual[:, 1::3] -= residual[:, 1::3].mean(1, keepdims=True)
    normal = basis.T @ basis + np.eye(basis.shape[1]) * 1e-6
    return np.linalg.solve(normal, basis.T @ residual.T).T.astype(np.float32)


def project_head(pm, body_arch, vertices, joints):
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
    return dict(origin=joints[js[0]].tolist(), coefficients=[x.tolist() for x in st.pca_weights],
                translations=[x.tolist() for x in st.translations])


def presets(model, head, dataset, registration):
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
    coeffs = project_body(model, np.stack([s.neutral_vertices for s in selected.values()]))
    rows = registration["registrations"]
    return {name: dict(sample=s.sample_id, scale=rows[s.sample_id]["scale"], global_coeffs=c.tolist(),
                       head=project_head(head, model.archetype, s.neutral_vertices, s.world_joints))
            for (name, s), c in zip(selected.items(), coeffs)}
