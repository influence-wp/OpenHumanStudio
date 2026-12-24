"""Run each side from a clean working directory without its sibling."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/metacha-creature-calibration"


def isolated(workspace, blocked, program):
    # Editable installs on a developer's machine must not hide an accidental dependency.
    setup = f"""
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {blocked!r}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, Block())
"""
    subprocess.run([sys.executable, "-s", "-c", setup + dedent(program)], cwd=workspace,
                   env={**os.environ, "PYTHONPATH": ""}, check=True)


def test_standalone_skill(tmp_path):
    shutil.copytree(SKILL, tmp_path, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist"))
    isolated(tmp_path, ("openhuman", "scripts", "skills"), """
        import importlib
        import pkgutil
        import metacha_creature_calibration as skill
        for module in pkgutil.walk_packages(skill.__path__, skill.__name__ + "."):
            importlib.import_module(module.name)
        from pathlib import Path
        from fastapi.testclient import TestClient
        from metacha_creature_calibration.studio_app.calibration import create_app
        with TestClient(create_app(Path.cwd())) as client:
            assert client.get("/calibration").status_code == 200
            assert client.get("/api/calibration/ui/calibration-view.js").status_code == 200
    """)


def test_metacha_without_skill(tmp_path):
    shutil.copytree(ROOT / "openhuman", tmp_path / "openhuman",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/train_metacha.py", tmp_path / "scripts")
    isolated(tmp_path, ("skills", "metacha_creature_calibration"), """
        from pathlib import Path
        from fastapi.testclient import TestClient
        from scripts.train_metacha import training_config
        from openhuman.rigger.neutral import NeutralEditor
        from openhuman.studio_app.server import CharacterEditor, create_app
        assert all(training_config())
        app = create_app(CharacterEditor(), Path("exports"), {"demo": (Path("models"), "creature")})
        with TestClient(app) as client:
            page = client.get("/")
            assert page.status_code == 200 and "/api/calibration/lib" not in page.text
            assert client.get("/api/metacha").json()["default"] == "demo"
            assert client.get("/calibration").status_code == 404
            assert client.get("/api/metacha/lib/unknown.js").status_code == 404
    """)
