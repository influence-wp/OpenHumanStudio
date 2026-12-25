"""Replay a frozen endpoint report through Studio's strict solver, without a server or gesture fitting."""
import argparse
import json
from pathlib import Path

from fastapi import HTTPException

from openhuman.rigger.neutral import NeutralEditor
from openhuman.studio_app.metacha import NeutralEdit, solve


def named_endpoints(path):
    """Replay accepted absolute targets. A retrained PCA column can change meaning."""
    for row in json.loads(path.read_text(encoding="utf8")):
        key = row["key"]
        if not row["ok"]:
            continue
        if (key.startswith(("measure/", "landmark/"))
                or key.startswith("face/") and not key.rsplit("/", 1)[1].isdigit()):
            yield row["preset"], row["symmetric"], {key: row["value"]}, 1.


def check(model, source):
    failures = []
    tested = 0
    for preset, linked, values, _ in named_endpoints(source):
        tested += 1
        try:
            solve(model, NeutralEdit(preset=preset, symmetric=linked, values=values))
        except HTTPException as exc:
            if exc.status_code != 422:
                raise
            failures.append(dict(preset=preset, symmetric=linked, values=values, reason=exc.detail))
    if not tested:
        raise ValueError("No previously accepted named endpoints in the baseline")
    return dict(tested=tested, passed=tested-len(failures), failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Profile with trained models/")
    parser.add_argument("--source", type=Path, required=True, help="Previous qa/endpoints.json")
    parser.add_argument("--out", type=Path, required=True, help="New regression report")
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("Keep the baseline separate from the report")
    result = check(NeutralEditor(args.root / "models"), args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(args.root.name, result["passed"], "/", result["tested"], args.out)
    raise SystemExit(int(bool(result["failures"])))
