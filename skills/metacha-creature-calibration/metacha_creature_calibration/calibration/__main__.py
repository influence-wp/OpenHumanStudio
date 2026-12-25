"""Initial rigging and pre-training calibration from meshes and registered identities."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from ..core.specs import ArchetypeSpec
from ..datasets.base import CustomFolderLoader
from .experience import nearest, remember
from .propose import generate, pick
from .views import render
from .workflow import fingerprint, prepare, read_json, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    studio = sub.add_parser("studio", help="Start the standalone local calibration editor")
    studio.add_argument("--workspace", type=Path, default=Path.cwd())
    studio.add_argument("--reference", type=Path)
    pair = sub.add_parser("paired", help="Prepare a portable body/head dataset and reports")
    pair.add_argument("directory", type=Path)
    pair.add_argument("--profile", default="anny", choices=("anny", "smal"))
    pair.add_argument("--smal-dir", type=Path, default=Path("data/SMAL"))
    pair.add_argument("--dataset", type=Path, help="Existing registered dataset with body/ and face/")
    head = sub.add_parser("bind-head", help="Calibrate ANny face, tongue and registered hm08 oral skinning")
    head.add_argument("source", type=Path, help="Registered hm08 mouth NPZ")
    head.add_argument("directory", type=Path)
    rig = sub.add_parser("autorig", help="Bind a bare mesh and audit core-only skinning")
    rig.add_argument("source", type=Path)
    rig.add_argument("directory", type=Path)
    rig.add_argument("--up", choices=["Y", "Z"], default="Y")
    rig.add_argument("--profile", choices=["auto", "humanoid", "chain"], default="auto")
    rig.add_argument("--annotations", type=Path)
    rig.add_argument("--reference", type=Path, help="Local MetaHuman form-v1.bin")
    edit = sub.add_parser("edit", help="Replay calibration commands without a browser")
    edit.add_argument("source", type=Path)
    edit.add_argument("directory", type=Path)
    edit.add_argument("commands", type=Path)
    edit.add_argument("--views", action="store_true")
    for action in ("views", "generate", "pick", "prepare", "review", "remember", "search"):
        p = sub.add_parser(action)
        if action != "review":
            p.add_argument("source", type=Path)
        if action != "search":
            p.add_argument("directory", type=Path)
        if action in ("remember", "search"):
            p.add_argument("library", type=Path)
        if action == "views":
            p.add_argument("--up", choices=["Y", "Z"], default="Y")
        if action in ("remember", "review"):
            p.add_argument("evidence")
        if action == "review":
            p.add_argument("status", choices=["PASS", "REVIEW", "FAIL"])
        if action == "generate":
            p.add_argument("annotations", type=Path)
        if action == "pick":
            p.add_argument("view")
            p.add_argument("x", type=int)
            p.add_argument("y", type=int)
    args = parser.parse_args()
    act = args.action
    if act == "studio":
        import uvicorn
        from ..studio_app.calibration import create_app
        app = create_app(args.workspace.resolve(), template=args.reference)
        uvicorn.run(app, host="127.0.0.1", port=8080)
        return
    if act == "bind-head":
        from .anny_head import bind_head
        bind_head(args.source, args.directory)
        return
    if act == "paired":
        from .paired import prepare_pair
        prepare_pair(args.directory, args.profile, args.smal_dir, args.dataset)
        return
    if act == "edit":
        from .editor import CalibrationEditor
        editor = CalibrationEditor(ArchetypeSpec.load(args.source))
        for command in json.loads(read_json(args.commands)):
            editor.execute(command)
        path = editor.save(args.directory)
        if args.views:
            render(editor.arch, path / "views")
        print(path)
        return
    if act == "review":
        review(args.directory, args.status, args.evidence)
        return
    if act in ("prepare", "remember"):
        data = CustomFolderLoader.load_body(args.source)
        if act == "prepare":
            print(prepare(data, args.directory)["status"])
        elif act == "remember":
            print(remember(args.library, data, args.directory, args.evidence))
        return
    if act == "search":
        print(json.dumps(nearest(args.library, ArchetypeSpec.load(args.source)), ensure_ascii=False))
        return
    direct = act in ("views", "autorig")
    info = {} if direct else json.loads(read_json(args.directory / "mesh.json"))
    if args.source.is_dir():
        arch = ArchetypeSpec.load(args.source)
    else:
        mesh = trimesh.load(args.source, force="mesh", process=False)
        arch = ArchetypeSpec(args.source.stem, "creature", args.up if direct else info["up"],
                             np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32))
    if act == "autorig":
        from .autorig import bind
        from .rig_audit import audit
        from .workflow import write_json
        args.directory.mkdir(parents=True)
        if args.annotations:
            render(arch, args.directory / "source")
            generate(arch, args.directory / "source", json.loads(read_json(args.annotations)))
        profile = bind(arch, args.profile, visual=bool(args.annotations), reference=args.reference)
        arch.save(args.directory / "archetype")
        arch = ArchetypeSpec.load(args.directory / "archetype")
        result = audit(arch, args.directory)
        write_json(args.directory / "rig.json", dict(result, profile=profile))
        print(profile, result["status"])
        render(arch, args.directory / "views")
        return
    if act == "views":
        render(arch, args.directory)
        return
    if fingerprint(arch.vertices, arch.faces, arch.up_axis) != info["key"]:
        raise ValueError("Mesh changed since rendering")
    if act == "pick":
        face, vertex, xyz = pick(arch, args.directory, [args.view, args.x, args.y])
        print("face", face, "vertex", vertex, "xyz", xyz)
        from .checks import region_weights
        for names, weights in (([r.name for r in arch.regions], region_weights(arch)),
                               (arch.skeleton.joint_names if arch.skeleton else [], arch.default_skin_weights)):
            if names and weights is not None:
                print({names[i]: float(weights[vertex, i]) for i in np.argsort(-weights[vertex])[:6]
                       if weights[vertex, i] > 0})
    else:
        candidate = generate(arch, args.directory, json.loads(read_json(args.annotations)))
        target = args.directory / "candidate"
        candidate.save(target)
        render(candidate, target / "views")


if __name__ == "__main__":
    main()
