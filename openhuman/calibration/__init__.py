"""Optional producer. Training and review verification use files only."""
from importlib import import_module
from pathlib import Path


def component(module):
    """Prefer the co-versioned checkout. Installed Studio builds may use the standalone wheel."""
    folder = Path(__file__).resolve().parents[2] / "skills/metacha-creature-calibration"
    if (folder / "metacha_creature_calibration/__init__.py").is_file():
        return import_module(f"skills.metacha-creature-calibration.metacha_creature_calibration.{module}")
    return import_module(f"metacha_creature_calibration.{module}")
