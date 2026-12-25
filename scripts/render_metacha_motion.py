"""Capture synchronized views from the real MetaCha renderer in a private Studio session."""
import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from playwright.async_api import async_playwright
import torch

from openhuman.anim_driver.cmu import read_bvh
from openhuman.anim_driver.performance import evaluate, expression_probe, facial_clip, timeline
from openhuman.rigger.neutral import NeutralEditor
from openhuman.studio_app.metacha import NeutralEdit
from scripts.check_metacha_motion import bind
from scripts.check_studio_mcp import offline_studio


def sample(frames, rate):
    fps, x, path, angles = frames
    # Pick actual evaluated source frames, including the final frame.
    ix = np.linspace(0, len(x)-1, round((len(x)-1)*rate/fps)+1).round().astype(int)
    return rate, x[ix], None if path is None else path[ix], None if angles is None else angles[ix]


def views(height, eye, dental, rotation, body):
    def shot(label, kind, rect, center, span, axis, lock=False):
        x, y, w, h = rect
        r = rotation if lock else np.eye(3)
        return dict(label=label, kind=kind, x=x, y=y, w=w, h=h, center=center.tolist(),
                    span=float(span), axis=(r@axis).tolist(), up=r[:, 1].tolist())

    portrait = eye+rotation@[0., -.006*height, -.018*height]
    if body:
        left = shot("全身动作", "body", (0, 0, 610, 700), np.array([0., height*.50, 0.]),
                    1.17*height, [.77, .08, 1.])
        right = shot("面部跟随", "head", (624, 0, 912, 375), portrait, .172*height, [.1, 0., 1.])
    else:
        left = shot("正面表情", "head", (0, 0, 826, 700), portrait, .189*height, [0., 0., 1.])
        right = shot("侧面口型", "head", (840, 0, 696, 375), portrait, .16*height, [.93, .014, 1.])
    close = dental+rotation@[0., -.004*height, .005*height]
    mouth = shot("牙列与舌", "mouth", (right["x"], 389, right["w"], 311), close,
                 .044*height, [.53, -.10, 1.], True)
    return [left, right, mouth]


@asynccontextmanager
async def setup(browser, args, edit):
    with offline_studio(args.directory) as (call, route):
        state = await call("studio_status")
        await call("studio_edit", revision=state["revision"], profile="anny", **edit.model_dump())
        page = await browser.new_page(viewport={"width": 1600, "height": 900})
        await page.route("**/*", route)
        page.on("pageerror", lambda err: print("Page error", err, flush=True))
        await page.goto("http://127.0.0.1:8080/")
        await page.locator("#status[data-revision]").wait_for()
        await page.wait_for_function("() => document.getElementById('canvas').dataset.textures==='ready'")
        await page.evaluate(Path(__file__).with_suffix(".js").read_text(encoding="utf-8"))
        try:
            yield page
        finally:
            await page.close()


async def capture(page, args, model, rig):
    names = rig.schema.gui_control_names
    index = rig.skeleton.joint_names.index
    n = len(model.body.archetype.vertices)
    rest = rig.neutral_vertices.cpu().numpy()
    height = float(np.ptp(rest[:n, 1]))
    eyes = rig.bind_matrices[[index("eye.L"), index("eye.R")], :3, 3].mean(0).cpu().numpy()
    dental = rest[n:].mean(0)
    segments = []
    for i, face in enumerate(args.face):
        clip = facial_clip(face, names)
        motion = read_bvh(args.body[i]) if args.body else None
        frames = sample(timeline(rig, clip, motion), args.fps)
        label = args.title[i] if args.title else face.stem
        segments.append((label, frames))
    if args.probe:
        frames = sample(timeline(rig, expression_probe(names)), args.fps)
        segments.append(("表情测试  ·  眨眼、微笑、闭唇与伸舌", frames))
    total = sum(len(frames[1]) for _, frames in segments)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    number = 0
    temporary = out.with_suffix(".part.mp4")
    with av.open(str(temporary), "w", options={"movflags": "+faststart"}) as video:
        stream = video.add_stream("libx264", rate=args.fps)
        stream.width, stream.height, stream.pix_fmt = 1600, 900, "yuv420p"
        stream.options = {"crf": "16", "preset": "medium"}
        for k, (title, frames) in enumerate(segments):
            curves, path = frames[1:3]
            offset = 0
            for batch, matrices in evaluate(rig, frames):
                for points, joint in zip(batch, matrices):
                    head = joint[index("head")]
                    r = head[:3, :3].astype(float)
                    travel = path[offset] if path is not None else np.zeros(3)
                    shift = travel*[1, 0, 1]
                    points -= shift
                    origin = head[:3, 3]-shift
                    shots = views(height, r@eyes+origin, r@dental+origin, r, path is not None)
                    def value(name):
                        return float(curves[offset, names.index(name)])
                    levels = [value("jawOpen"), (value("mouthSmileLeft")+value("mouthSmileRight"))*.5,
                              value("eyeBlinkLeft"), value("eyeBlinkRight")]
                    is_probe = args.probe and k == len(segments)-1
                    if is_probe:
                        levels = [value("jawOpen"), value("mouthClose"), value("tongueOut"), value("eyeBlinkLeft")]
                    data = dict(probe=is_probe, points=base64.b64encode(points.astype("<f4").tobytes()).decode(),
                                rotation=r.ravel().tolist(), views=shots, travel=travel.tolist(),
                                title=title, info=f"ANny    /    {len(names)} 个表情通道    /    片段 {k+1} / {len(segments)}",
                                progress=(number+1)/total, fps=args.fps, frame=number, levels=levels,
                                still=number in args.stills)
                    pixels = base64.b64decode(await page.evaluate("data=>window.captureMotion(data)", data))
                    if data["still"]:
                        out.with_name(f"{out.stem}-{number:04d}.png").write_bytes(pixels)
                    with Image.open(BytesIO(pixels)) as image:
                        frame = av.VideoFrame.from_image(image)
                    for packet in stream.encode(frame):
                        video.mux(packet)
                    offset += 1
                    number += 1
                    if number % 24 == 0 or number == total:
                        print(out, number, "/", total, flush=True)
        for packet in stream.encode():
            video.mux(packet)
    temporary.replace(out)


async def main(args):
    data = json.loads(args.edit.read_text(encoding="utf-8-sig")) if args.edit else {"appearance": {"hair/style": 1}}
    edit = NeutralEdit.model_validate(data.get("edit", data))
    model = NeutralEditor(args.directory/"anny"/"models")
    rig = bind(model, edit, args.rig, "cuda" if torch.cuda.is_available() else "cpu")
    async with async_playwright() as driver:
        browser = await driver.chromium.launch(channel=args.browser, args=["--enable-unsafe-swiftshader"])
        try:
            async with setup(browser, args, edit) as page:
                await capture(page, args, model, rig)
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Studio model root")
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--face", action="append", type=Path, default=[])
    parser.add_argument("--probe", action="store_true", help="追加 Studio 内置表情测试")
    parser.add_argument("--body", action="append", type=Path)
    parser.add_argument("--title", action="append")
    parser.add_argument("--edit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stills", type=int, nargs="*", default=[])
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--browser", default="msedge")
    args = parser.parse_args()
    if not args.face and not args.probe:
        parser.error("Pass --face or --probe")
    if args.fps <= 0:
        parser.error("Expected a positive frame rate")
    if any(items and len(items) != len(args.face) for items in (args.title, args.body)):
        parser.error("Pass one --title / --body per --face")
    asyncio.run(main(args))
