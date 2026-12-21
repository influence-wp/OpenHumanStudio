"""Helper CLI to download open-source benchmark datasets (USC-ICT/ICT-FaceKit & Naver Anny)."""

from __future__ import annotations

from pathlib import Path
import argparse
import subprocess
import sys

from openhuman.datasets.ict_facekit import ICTFaceKitAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch open-source datasets for OpenHumanStudio")
    parser.add_argument(
        "--dataset",
        choices=["ict-facekit", "anny", "all"],
        required=True,
        help="Which open-source dataset/model to download/install",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    data_root = Path(args.data_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("ict-facekit", "all"):
        print("[Fetch] Cloning USC-ICT/ICT-FaceKit (100 identities + 53 FACS expressions)...")
        dst = ICTFaceKitAdapter.download(data_root / "ICT-FaceKit")
        print(f"  -> Ready at {dst}")

    if args.dataset in ("anny", "all"):
        print("[Fetch] Installing Naver `anny` (Apache-2.0 MakeHuman parametric body)...")
        subprocess.run([sys.executable, "-m", "pip", "install", "anny"], check=True)
        print("  -> `anny` installed!")


if __name__ == "__main__":
    main()
