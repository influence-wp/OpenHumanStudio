"""Mount the independent calibration editor when available."""

from fastapi import APIRouter

from ..calibration import component


def calibration_routes(root):
    try:
        tool = component("studio_app.calibration")
    except ModuleNotFoundError as exc:
        if exc.name != "metacha_creature_calibration":
            raise
        return APIRouter()
    template = next((root / "benchmarks/humanoit_home").rglob("form-v1.bin"), None)
    three = root / "benchmarks/humanoit/node_modules/three"
    return tool.calibration_routes(root, template=template, three=three)
