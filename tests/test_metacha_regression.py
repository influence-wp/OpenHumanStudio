"""Reproducible checks for target compatibility."""
import json

import pytest

from scripts import check_metacha_regression as regression


def test_regression_preserves_old_targets_and_excludes_numbered_modes(tmp_path):
    source = tmp_path / "endpoints.json"
    keys = ["measure/Neck", "measure/Masculine/Feminine", "landmark/lip.left/x",
            "face/lip/scale", "face/lip/0", "shape/neck/0", "joint/neck/0", "measure/Hip"]
    source.write_text(json.dumps([
        dict(preset="mean", key=key, symmetric=False, value=.017, ok=key != "measure/Hip")
        for key in keys
    ]), encoding="utf8")
    assert list(regression.named_endpoints(source)) == [("mean", False, {key: .017}, 1.) for key in keys[:4]]


def test_rejected_target_is_a_failure_and_empty_baseline_is_invalid(tmp_path, monkeypatch):
    def strict(model, request):
        assert request.values == {"measure/Hip": .93}
        raise regression.HTTPException(422, "out of range")

    monkeypatch.setattr(regression, "solve", strict)
    source = tmp_path / "endpoints.json"
    source.write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="No previously accepted"):
        regression.check(None, source)
    source.write_text(json.dumps([dict(preset="mean", key="measure/Hip", value=.93, symmetric=True, ok=True)]))
    result = regression.check(None, source)
    assert result["passed"] == 0 and result["tested"] == 1
    assert result["failures"][0]["reason"] == "out of range"
