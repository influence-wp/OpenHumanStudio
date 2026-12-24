"""Compatibility CLI. Model operations stay in the trainer process."""
import argparse
import json
from pathlib import Path
import sys

from . import component
from .workflow import read_json, write_json


def main():
    if sys.argv[1:2] not in (["train"], ["feedback"]):
        return component("calibration.__main__").main()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "feedback"))
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "feedback":
        from ..core.body_model import BodyModel
        from .feedback import evaluate_cases
        args.directory.mkdir(parents=True, exist_ok=True)
        result = evaluate_cases(BodyModel.load(args.source), json.loads(read_json(args.path)))
        write_json(args.directory / "feedback.json", result)
    else:
        from ..datasets.base import CustomFolderLoader
        from ..trainer import BodyTrainer
        if args.path.exists():
            raise FileExistsError(args.path)
        data = CustomFolderLoader.load_body(args.source)
        model, metrics = BodyTrainer().train(data, calibration=args.directory)
        model.save(args.path)
        print(metrics)


if __name__ == "__main__":
    main()
