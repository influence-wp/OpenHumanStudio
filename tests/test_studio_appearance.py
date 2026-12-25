from base64 import b64decode

import numpy as np
import pytest

from openhuman.core.teeth import (TeethProperties, articulated_mouth, bite_clearance, deform_teeth_vertices,
                                 fit_mouth, mouth_transform, oral_asset)
from openhuman.studio_app.appearance import dental_basis, surface_maps
from openhuman.studio_app.metacha import encode


def test_licensed_mouth_assembly_and_registration():
    asset = oral_asset()
    v, f = asset["vertices"], asset["faces"]
    jaw, _, gum, tooth = asset["tags"].T
    assert f.max() < len(v) and asset["uv"].shape == (*f.shape, 2)
    assert np.isfinite(v).all() and np.all((0 <= asset["uv"]) & (asset["uv"] <= 1))
    assert len(np.unique(asset["tongue"])) == 226 and len(asset["anchor_ids"]) == 418
    assert np.all(np.ptp(gum[f], axis=1) == 0)
    for arch in (0, 1):
        assert np.array_equal(np.unique(tooth[(jaw == arch) & (gum == 0)]), np.arange(16))
    # Independent scale and displacement of the registered cavity, including a change in height.
    body = np.zeros((13718, 3))
    scale = np.array([.83, 1.19, 1.02])
    origin = np.array([.03, -.02, .001])
    body[asset["anchor_ids"]] = asset["reference"]*scale+origin
    frame = mouth_transform(body)
    np.testing.assert_allclose(frame["origin"], origin)
    np.testing.assert_allclose(frame["scale"], scale)
    assert len(b64decode(surface_maps(encode)["uv"])) == 27420*3*2*4


def test_oral_field_reproduces_affine_identity_changes():
    asset = oral_asset()
    body = np.zeros((13718, 3))
    linear = np.array([[.98, .03, 0.], [0., 1.07, .02], [.04, -.03, .96]])
    offset = [.01, -.03, .006]
    body[asset["field_ids"]] = asset["field_rest"].astype(float)@linear + offset
    fitted = fit_mouth(asset["vertices"], body, mouth_transform(body))
    np.testing.assert_allclose(fitted, asset["vertices"]@linear+offset, rtol=0., atol=2e-7)


def test_occlusion_resolved_without_moving_attached_gums():
    a = oral_asset()
    params = TeethProperties(upper_shift=-1, lower_shift=1, overbite=1, tooth_length=1, polycanine=1)
    raw = deform_teeth_vertices(a["vertices"], a["tags"], params)
    aligned, gap = articulated_mouth(params)
    assert gap > .001 and bite_clearance(raw, a["faces"], a["tags"]) > .001
    assert bite_clearance(aligned, a["faces"], a["tags"]) == 0
    gums = a["tags"][:, 2] == 1
    np.testing.assert_array_equal(aligned[gums], raw[gums])
    assert articulated_mouth(TeethProperties())[1] == 0


@pytest.mark.parametrize("seed", (0, 2, 19))
def test_browser_basis_matches_export(seed):
    raw = dental_basis(encode)
    base = np.frombuffer(b64decode(raw["vertices"]), "<f4").reshape(-1, 3)
    rng = np.random.default_rng(seed)
    values = {key: rng.uniform(.1, .9) for key in TeethProperties.__dataclass_fields__}
    values["upper_shift"] = -.98
    expected, gap = articulated_mouth(TeethProperties(**values))
    values["product"] = values["tooth_spacing"]*values["narrowness"]
    preview = base.copy()
    for key, buf in raw["deltas"].items():
        preview += values[key]*np.frombuffer(b64decode(buf), "<f4").reshape(-1, 3)
    tags = np.frombuffer(b64decode(raw["tags"]), "<f4").reshape(-1, 4)
    preview[:, 1] += (.5-tags[:, 0])*(1-tags[:, 2])*gap
    np.testing.assert_allclose(preview, expected, atol=8.e-7, rtol=0.)
