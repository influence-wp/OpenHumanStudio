"""Surface picks reviewed on the registered head topologies, in crop vertex order."""
import hashlib

import numpy as np


# Only the topology with the exact reviewed face ordering can use these picks.
# Paired patches store the left side. A centre patch can have bilateral details.
_ANNY = {
    "forehead": dict(center=244, side_l=2438, temple_l=2462),
    "cranium": dict(crown=876, parietal_l=3131, occipital=1792),
    "brow_l": dict(inner=2411, arch=2424, outer=2427),
    "eye_l": dict(inner=3551, upper=3530, outer=2231, lower=2256),
    "nose_bridge": dict(root=136, ridge=1476, side_l=2417),
    "nose_tip": dict(tip=297, ala_l=2484, nostril_l=2522, base=317),
    "cheek_l": dict(zygomatic=2421, apple=2396, hollow=3683),
    "ear_l": dict(helix=3971, rim=4171, lobe=3950, tragus=3970),
    "mouth_upper": dict(philtrum=1755, cupid_l=2644, center=467, edge_l=2635, corner_l=2612),
    "mouth_lower": dict(center=495, edge_l=2666, fold=491),
    "jaw_chin": dict(chin=1575, menton=1638, angle_l=2888, side_l=3688),
}
_SMAL = {
    "forehead": dict(center=517, side_l=255, temple_l=394),
    "cranium": dict(crown=508, parietal_l=389),
    "brow_l": dict(inner=182, arch=356, outer=171),
    "eye_l": dict(inner=1145, upper=1151, outer=1159, lower=1203),
    "nose_bridge": dict(root=41, ridge=9, side_l=268),
    "nose_tip": dict(tip=522, ala_l=460, nostril_l=565, base=538),
    "cheek_l": dict(zygomatic=337, apple=161, hollow=159),
    "ear_l": dict(helix=126, rim=152, lobe=130, tragus=97),
    "muzzle": dict(philtrum=535, pad_l=398, center=5, edge_l=234, corner_l=228),
    "jaw_chin": dict(lower=10, chin=8, angle_l=34, side_l=232),
}
_HANDLES = dict(forehead="center", cranium="crown", brow_l="arch", eye_l="upper",
                nose_bridge="ridge", nose_tip="tip", cheek_l="apple", ear_l="rim",
                mouth_upper="center", mouth_lower="center", jaw_chin="chin", muzzle="philtrum")
_HEADS = {"6bff2ed82f5fde068631": _ANNY, "a8824257dfe7be826823": _SMAL}


def mark_head(arch):
    """Seed a new paired dataset only. Never replace picks made in the calibration editor."""
    digest = hashlib.sha256(arch.faces.astype("<i4").tobytes()).hexdigest()[:20]
    template = _HEADS.get(digest)
    regions = {r.name for r in arch.regions}
    required = set(template or {})
    required.update(r[:-2]+"_r" for r in (template or {}) if r.endswith("_l"))
    if not template or not regions.issuperset(required) or arch.symmetry_vertex_map is None:
        return
    for region, points in template.items():
        other = region[:-2] + "_r" if region.endswith("_l") else region
        for label, i in points.items():
            peer = label[:-2] + "_r" if label.endswith("_l") else label
            for name, part, vertex in ((region, label, i), (other, peer, int(arch.symmetry_vertex_map[i]))):
                arch.landmarks.setdefault(f"detail.{name}.{part}", vertex)
                if label == _HANDLES[region]:
                    arch.landmarks.setdefault("handle." + name, vertex)
    check_markers(arch)


def check_markers(arch):
    """Check editable landmarks without interpreting anatomical and skeleton references."""
    if arch.domain != "face":
        return {}
    regions = {r.name for r in arch.regions}
    layers = {"handle": {}, "detail": {}}
    for key, i in arch.landmarks.items():
        kind, _, tag = key.partition(".")
        if kind not in layers or "." not in key:
            continue
        group, _, label = tag.partition(".")
        if (group not in regions or "/" in tag or (kind == "detail") != bool(label)
                or "." in label or tag.endswith(".")):
            raise ValueError(f"Invalid facial landmark or region: {key}")
        if (not isinstance(i, (int, np.integer)) or not 0 <= i < arch.num_vertices
                or (arch.attachment_weights is not None and arch.attachment_weights[i] <= 0)):
            raise ValueError(f"Facial landmark outside attached surface: {key}")
        if i in layers[kind]:
            raise ValueError(f"Duplicate facial landmarks: {layers[kind][i]} / {key}")
        layers[kind][int(i)] = key
    mirror = arch.symmetry_vertex_map
    partners = {r.name: r.symmetric_partner or r.name for r in arch.regions}
    if mirror is not None:
        for layer in layers.values():
            for i, key in layer.items():
                if mirror[i] not in layer:
                    raise ValueError(f"Missing mirrored facial landmark: {key}")
                opposite = layer[mirror[i]]
                if partners[key.split(".")[1]] != opposite.split(".")[1]:
                    raise ValueError(f"Inconsistent mirrored facial region: {key}")
    return {kind: {name: i for i, name in layer.items()} for kind, layer in layers.items() if layer}
