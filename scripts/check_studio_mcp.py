"""Read the live MCP status, optionally compare browser edits with one MCP batch."""
import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import sys
from urllib.parse import parse_qs, urlsplit

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def unpack(data):
    length, vertices, joints = struct.unpack_from("<III", data)
    arrays = data[12 + (length+3)//4*4:]
    assert len(arrays) == (vertices+joints)*4
    return json.loads(data[12:12+length]), arrays


async def drag_check(page, call, state, screenshots):
    """Check local preview, one commit and the MCP readback for each pointer gesture."""
    events, errors, results = [], [], []
    page.on("request", lambda r: events.append(urlsplit(r.url).path.rsplit("/", 1)[-1]) if r.method == "POST" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))

    async def ready():
        await page.locator(f'#status[data-revision="{state["revision"]}"]').wait_for(timeout=30000)

    async def check_fields(prefix):
        fields = page.locator(f'[data-control^="{prefix}"]')
        visible = await fields.evaluate_all("rows => rows.map(row => row.dataset.control)")
        data = await call("studio_controls", query=prefix, limit=50)
        for r in data["controls"]:
            if r["unit"] == "sigma":
                assert r["peak_mm_per_sigma"] > 0
                if "regional_energy" in r:
                    assert 0 < r["regional_energy"] <= 1.000001
        expected = [r["key"] for r in data["controls"] if not r.get("locked")]
        assert visible and sorted(visible) == sorted(expected), (visible, expected)
        return len(visible)

    async def drag(target, dx, dy):
        nonlocal state
        await target.scroll_into_view_if_needed()
        box = await target.bounding_box()
        x, y = box["x"] + box["width"]/2, box["y"] + box["height"]/2
        await page.mouse.move(x, y)
        events.clear()
        await page.evaluate("performance.clearResourceTimings()")
        before = await page.locator("#canvas").screenshot()
        await page.mouse.down()
        await page.mouse.move(x + dx, y + dy, steps=15)
        await page.locator("#qstate.pending").wait_for(timeout=4000)
        # The contour or the geometry must already have changed before mouseup.
        assert await page.locator("#canvas").screenshot() != before
        assert "edit" not in events, events
        assert (await call("studio_status"))["revision"] == state["revision"]
        async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
            await page.mouse.up()
        response = await event.value
        assert response.ok, await response.text()
        info, _ = unpack(await response.body())
        state = await call("studio_status")
        assert info["revision"] == state["revision"] and events.count("edit") == 1, events
        assert events.count("directions") == 1, events
        await ready()
        assert state["quality"]["outside_mm"] <= .001 and not state["quality"]["inverted_bones"]
        durations.append(await page.evaluate("""() => Object.fromEntries(performance.getEntriesByType('resource')
            .filter(r => r.name.includes('/directions?') || r.name.includes('/edit?'))
            .map(r => [new URL(r.name).pathname.split('/').pop(), Math.round(r.duration)]))"""))

    async def check_look(profile):
        nonlocal state
        if not await page.locator('[data-tab="eyes"]').is_visible():
            return 0
        fixed = state["values"]
        before_geometry = None
        async def edit(locator, key, expected):
            nonlocal state, before_geometry
            canvas = page.locator("#canvas")
            before = await canvas.evaluate("c=>c.toDataURL()")
            async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
                await locator.click()
            response = await event.value
            assert response.ok, await response.text()
            _, geometry = unpack(await response.body())
            if before_geometry is None:
                before_geometry = geometry
            assert before_geometry == geometry
            state = await call("studio_status")
            assert state["values"] == fixed
            await ready()
            assert await canvas.evaluate("c=>c.toDataURL()") != before, key
            if expected is None:
                assert key not in state["appearance"]
            else:
                assert state["appearance"][key] == expected
            actual = await call("studio_appearance", query=key)
            assert actual["revision"] == state["revision"]
            field = actual["controls"][0]
            assert field["value"] == (field["default"] if expected is None else expected)

        await page.locator('[data-tab="eyes"]').click()
        await edit(page.locator('[data-appearance="eye_l/iris"] .swatch').nth(5), "eye_l/iris", "#6583a8")
        assert state["appearance"]["eye_r/iris"] == "#6583a8"
        await page.locator('[data-eye="eye_r"]').click()
        await edit(page.locator('[data-appearance="eye_r/iris"] .swatch').nth(3), "eye_r/iris", "#5d805d")
        assert state["appearance"]["eye_l/iris"] == "#6583a8"
        if screenshots:
            await page.screenshot(path=screenshots/(profile+"-eyes.png"))
        has_teeth = await page.locator('[data-tab="teeth"]').is_visible()
        if profile in ("anny", "smal"):
            assert has_teeth == (profile == "anny")
        if has_teeth:
            await page.locator('[data-tab="teeth"]').click()
            number = page.locator('[data-appearance="crown/tooth_length"] input[type=number]')
            async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
                await number.fill("35")
                await number.press("Enter")
            assert unpack(await (await event.value).body())[1] == before_geometry
            state = await call("studio_status")
            assert state["appearance"]["crown/tooth_length"] == .35
            await ready()
            if screenshots:
                await page.screenshot(path=screenshots/(profile+"-teeth.png"))
        await page.locator('[data-area="look"]').click()
        await edit(page.locator('[data-appearance="skin/base"] .swatch').nth(2), "skin/base",
                   "#e7b495" if profile == "anny" else "#b5793a")
        await edit(page.locator("#undo"), "skin/base", None)
        if has_teeth:
            assert state["appearance"]["crown/tooth_length"] == .35
        await page.locator('[data-area="face"]').click()
        return len(state["appearance"])

    async def check_measurements(profile):
        nonlocal state
        data = await call("studio_controls", query="measure/", limit=50)
        await page.locator('[data-area="body"]').click()
        await page.locator('[data-tab="measure"]').click()
        await page.locator('[data-view="free"]').click()
        ruler = "rgb(253, 134, 173)"
        colors = {"axis": ruler, "height": ruler, "circumference": "rgb(50, 237, 206)"}
        rows = [r for r in data["controls"] if r["measure_kind"] != "semantic"]
        group = None
        for i, r in enumerate(rows):
            if r["group"] != group:
                group = r["group"]
                await page.locator("#regions").select_option(group)
            await page.locator(f'[data-control="{r["key"]}"] label').click()
            tip = page.locator("#tooltip")
            assert await tip.is_visible()
            expected = colors.get(r["measure_kind"], "rgb(255, 199, 106)")
            actual = await tip.evaluate("el => getComputedStyle(el).color")
            assert actual == expected, (profile, r["key"], actual, expected)
            if screenshots:
                await page.locator("#stage").screenshot(path=screenshots/f"{profile}-measure-{i}.png")
        assert (await call("studio_status"))["revision"] == state["revision"]
        async with page.expect_download() as pending:
            await page.locator("#csv").click()
        download = await pending.value
        csv = (await download.path()).read_text(encoding="utf-8-sig")
        assert len(csv.splitlines()) == len(data["controls"])+1
        group = data["controls"][0]["group"]
        await page.locator("#regions").select_option(group)
        pins = {r["key"] for r in data["controls"] if r["group"] == group}
        for button, expected in (("#pinGroup", pins), ("#clearGroup", set())):
            async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
                await page.locator(button).click()
            response = await event.value
            assert response.ok, await response.text()
            state = await call("studio_status")
            assert state["values"].keys() == expected, state
            await ready()
        return len(rows)

    for profile in ("anny", "smal"):
        state = await call("studio_edit", revision=state["revision"], profile=profile, reset=True)
        await ready()
        durations = []
        tapes = await check_measurements(profile)
        joints = await call("studio_joints", revision=state["revision"],
                            query="jaw" if profile == "smal" else "upperarm01.L")
        bone = joints["joints"][0]
        # The original SMAL jaw is a core joint. A recalibrated jaw may have a surface anchor.
        assert bone["name"] == ("jaw" if profile == "smal" else "upperarm01.L")
        assert bone["role"] == ("surface" if profile == "smal" and bone["vertex"] is not None else "core")
        assert bone["length_delta_mm"] == 0. and not bone["follow_shape"]
        sculpt = page.locator('[data-tab="sculpt"]')
        if profile == "smal":
            assert await sculpt.is_hidden()
        elif await sculpt.is_visible():
            await sculpt.click()
            assert await check_fields("sculpt/proportions/") == 8
            await drag(page.locator('[data-control="sculpt/proportions/head_scale"] input[type=range]'), 24, 0)
            assert state["values"]["sculpt/proportions/head_scale"] > 0
            if screenshots:
                await page.screenshot(path=screenshots/"anny-sculpt.png")
        await page.locator('[data-tab="body"]').click()
        await page.locator("#regions").select_option("chest")
        count = await check_fields("shape/chest/")
        await drag(page.locator('[data-control="shape/chest/0"] input[type=range]'), 35, 0)
        assert state["values"]["shape/chest/0"] > 0, state["values"]
        await page.locator('[data-area="face"]').click()
        await page.locator('[data-layer="face"]').click()
        await page.locator('[data-view="front"]').click()
        await page.locator('#bones').click()
        if screenshots:
            await page.screenshot(path=screenshots/(profile+"-regions.png"))
        pos = await call("studio_landmarks", revision=state["revision"], query="face/nose_tip")
        target = page.locator('[data-point="face/nose_tip"]')
        await drag(target, 0, -8)
        assert await page.locator("#regions").input_value() == "nose_tip"
        assert await page.locator('#centerTools').is_visible()
        assert await page.locator('[data-control="face/nose_tip/x"]').count() == 0
        current = await call("studio_landmarks", revision=state["revision"], query="face/nose_tip")
        gain = (current["points"][0]["position_m"][1]-pos["points"][0]["position_m"][1])*1000
        assert gain > .1, (gain, state)
        pca = await check_fields("face/nose_tip/")
        await page.locator('[data-layer="landmark"]').click()
        target = page.locator('[data-point="landmark/cheek_r.apple"]')
        old = await call("studio_landmarks", revision=state["revision"], query="landmark/cheek")
        await drag(target, -7, -5)
        assert await page.locator("#regions").input_value() == "cheek_l"
        assert await page.locator("#pointChoice").input_value() == "cheek_l.apple"
        assert state["values"]["landmark/cheek_l.apple/x"] > 0, state["values"]
        # Visibility must preserve the selected tool, point, values and document.
        before = await page.locator("#canvas").evaluate("canvas=>canvas.toDataURL()")
        for visible in (False, True):
            await page.locator("#showPoints").click()
            assert await page.locator("#facePoints").is_visible() == visible
            assert await page.locator('[data-layer="landmark"].on').count() == 1
            assert await page.locator("#pointChoice").input_value() == "cheek_l.apple"
            assert await page.locator("#canvas").evaluate("canvas=>canvas.toDataURL()") == before
            assert (await call("studio_status"))["revision"] == state["revision"]
        cur = await call("studio_landmarks", revision=state["revision"], query="landmark/cheek")
        def xdelta(key):
            def find(items):
                return next(p["position_m"][0] for p in items["points"] if p["name"] == key)
            return (find(cur)-find(old))*1000
        left, right = xdelta("cheek_l.apple"), xdelta("cheek_r.apple")
        assert left > .1 and abs(left+right) < .01, (left, right)
        if screenshots:
            await page.screenshot(path=screenshots/(profile+"-details.png"))
        await page.locator('#bones').click()
        posts = list(events)
        await page.locator('#undo').click()
        await page.wait_for_function("rev => document.querySelector('#status').dataset.revision !== rev", arg=state["revision"])
        state = await call("studio_status")
        assert not any(k.startswith("landmark/") for k in state["values"]), state
        await page.locator("#regions").select_option("nose_tip")
        await page.locator("#pointChoice").select_option("nose_tip.tip")
        center = page.locator('[data-control="landmark/nose_tip.tip/x"]')
        for linked in (False, True):
            async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
                await page.locator("#mirror").set_checked(linked)
            response = await event.value
            assert response.ok, await response.text()
            state = await call("studio_status")
            await ready()
            assert state["symmetric"] is linked
            assert await center.count() == 0
            if not linked:
                await page.locator("#allowOffset").click()
                assert await center.is_visible()
                await page.locator("#allowOffset").click()
                assert await center.count() == 0
        looks = await check_look(profile)
        results.append(dict(profile=profile, appearance=looks, tapes=tapes, shape=count, nose_fields=pca, up_mm=round(gain, 3),
                            mirrored_mm=[round(left, 3), round(right, 3)], posts_per_gesture=posts,
                            request_ms=durations))
    assert not errors, errors
    return state, results


async def exercise(page, call, original, screenshots=None, gestures=False):
    if original["values"] or original.get("appearance") or original["preset"] != "mean" or not original["symmetric"]:
        raise RuntimeError("当前角色已有编辑，跳过写入测试。请在空闲的平均形态运行。")
    state = original
    meshes, writes, errors = {}, [], []

    def capture(response):
        url = urlsplit(response.url)
        if url.path == "/api/metacha/live/mesh" and response.ok:
            meshes[parse_qs(url.query)["revision"][0]] = response
        if url.path.endswith("/edit") and response.request.method == "POST":
            writes.append(response)

    async def ready():
        await page.locator('#status[data-revision="'+state["revision"]+'"]').wait_for(timeout=20000)
        assert await page.locator("#profile").input_value() == state["profile"]

    async def change(tool, **kwargs):
        nonlocal state
        state = await call(tool, revision=state["revision"], **kwargs)
        assert state["pid"] == original["pid"]
        await ready()

    page.on("response", capture)
    page.on("pageerror", lambda error: errors.append(str(error)))
    await page.goto("http://127.0.0.1:8080/", wait_until="domcontentloaded")
    await ready()
    assert await page.locator("main > aside").count() == 1
    assert await page.locator("#library select#regions").is_visible()
    assert await page.locator("#library #parameters").is_visible()
    results = {}
    drags = []
    try:
        for profile, limb in (("anny", "upperarm_l"), ("smal", "fore_upper_l")):
            if profile != state["profile"]:
                await change("studio_edit", profile=profile, reset=True)
            values = {"shape/chest/0": .12, f"joint/{limb}/0": .15, "face/nose_tip/scale": .02}
            boundary = await call("studio_edit", revision=state["revision"], values={"shape/chest/0": 4.},
                                  fit=True, preview=True)
            assert 0 < boundary["fraction"] < 1 and 0 < boundary["values"]["shape/chest/0"] <= 3
            test = await call("studio_edit", revision=state["revision"], values=values, preview=True)
            assert test["preview"] and (await call("studio_status"))["revision"] == state["revision"]
            writes.clear()
            for name, value in values.items():
                kind, region, mode = name.split("/")
                tab = "face" if kind == "face" else "body"
                await page.locator(f'[data-area="{tab}"]').click()
                if tab == "body":
                    await page.locator('[data-tab="body"]').click()
                await page.locator("#regions").select_option(region)
                box = page.locator(f'[data-control="{name}"] input[type=number]')
                await box.fill(str(value*100 if mode == "scale" else value))
                async with page.expect_response(lambda r: "/edit?revision="+state["revision"] in r.url) as event:
                    await box.press("Enter")
                response = await event.value
                assert response.ok, await response.text()
                info, browser_mesh = unpack(await response.body())
                observed = await call("studio_status")
                assert observed["revision"] == info["revision"] and observed["pid"] == original["pid"]
                state = observed
                await ready()
            assert state["values"] == values and len(writes) == len(values)
            await change("studio_reload", profile=profile)
            assert state["values"] == values
            assert unpack(await meshes[state["revision"]].body())[1] == browser_mesh
            await change("studio_edit", reset=True)
            await change("studio_edit", values=values)
            assert state["values"] == values
            _, batch_mesh = unpack(await meshes[state["revision"]].body())
            assert batch_mesh == browser_mesh and len(writes) == len(values)
            assert "已编辑 3 项" in await page.locator("#selection").inner_text()
            assert float(await page.locator('[data-control="face/nose_tip/scale"] input[type=number]').input_value()) == 2
            if screenshots:
                await page.screenshot(path=screenshots / (profile+".png"))
            assert not errors, errors
            results[profile] = dict(browser_edits=len(writes), mcp_edits=1, identical_bytes=len(batch_mesh),
                                    crossings=state["quality"]["crossings"], reversed=state["quality"]["reversed"])
            # Keep a local draft focused while MCP publishes. Blurring must not replay stale values.
            await box.fill("1")
            prior = state["revision"]
            state = await call("studio_edit", revision=prior, reset=True)
            async with page.expect_response(lambda r: "/edit?revision="+prior in r.url) as event:
                await box.press("Enter")
            conflict = await event.value
            assert conflict.status == 409
            await ready()
            assert float(await box.input_value()) == 0 and not errors
            assert (await call("studio_status"))["revision"] == state["revision"]
            results[profile]["stale_write"] = conflict.status
        if gestures:
            state, drags = await drag_check(page, call, state, screenshots)
    finally:
        # Only restore a revision observed by this test. Never overwrite a concurrent edit.
        if state["revision"] != original["revision"] and (await call("studio_status"))["revision"] == state["revision"]:
            await change("studio_edit", profile=original["profile"], reset=True)
    return dict(pid=state["pid"], models=results, gestures=drags, restored=state["profile"])


async def material_check(page, call, state, directory):
    """Compare genuine viewport renders with the exported oral geometry in an isolated Studio."""
    import numpy as np

    errors, images = [], []
    expression = None
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    await page.goto("http://127.0.0.1:8080/", wait_until="domcontentloaded")

    async def ready():
        await page.locator('#status[data-revision="'+state["revision"]+'"]').wait_for(timeout=30000)

    async def update(**kw):
        nonlocal state
        state = await call("studio_edit", revision=state["revision"], **kw)
        await ready()

    async def snap(name):
        await page.mouse.move(1, 1)
        await page.wait_for_function("() => document.querySelector('#canvas').dataset.textures === 'ready'")
        name = state["profile"]+"-"+name+".png"
        await page.screenshot(path=directory/name)
        images.append(name)

    async def click(selector):
        await page.locator(selector).click()

    async def obj():
        async with page.expect_download() as event:
            await click("#export")
        content = (await (await event.value).path()).read_text(encoding="utf8")
        _, oral = content.split("o teeth_oral\n")
        return np.array([row.split()[1:] for row in oral.splitlines() if row.startswith("v ")], float)

    await ready()
    for profile in ("anny", "smal"):
        await update(profile=profile, reset=True)
        await click('[data-area="body"]')
        await snap("body")
        await click('[data-area="look"]')
        await click('[data-view="front"]')
        await snap("portrait")
        if profile == "anny":
            await page.locator("#regions").select_option("hair")
            await update(appearance={"hair/style": 1, "hair/color": "#372820", "brows/thickness": .76})
            await click('[data-view="free"]')
            await snap("hair")
            await update(appearance={"hair/style": 2})
            await click('[data-view="front"]')
            await snap("bob")
            await update(appearance={"hair/style": 0})
        else:
            assert not (await call("studio_appearance", query="teeth"))["total"]
            await update(appearance={"skin/base": "#bc8348", "coat/opacity": .78, "coat/stripe": .53,
                                     "coat/size": .31, "coat/belly": .48})
            await click("#fit")
            await click('[data-view="free"]')
            await snap("coat")
            await click("#head")
        revision = state["revision"]
        for rig in ("soft", "side", "clay", "studio"):
            await page.locator("#lighting").select_option(rig)
            await snap(rig)
        assert (await call("studio_status"))["revision"] == revision
        await click('[data-area="face"]')
        binding = await call("studio_expression", revision=revision)
        assert await page.locator("#expression").is_visible() == binding["available"]
        if profile == "smal":
            assert not binding["available"]
        if binding["available"]:
            assert len(binding["controls"]) == 52
            await update(values={"landmark/mouth_upper.philtrum/z": .0015}, appearance={"crown/tooth_length": .4})
            revision = state["revision"]
            expression = await call("studio_expression", revision=revision, probe=True)
            assert expression["frames"] == 73 and not expression["failed"]
            assert expression["max_lower_lip_edge_ratio"] < 1.5
            custom = await call("studio_expression", revision=revision, frames=[
                {"jawOpen": 1., "mouthClose": 1.}, {"tongueOut": 1.}, {"eyeBlinkLeft": .9}])
            assert not custom["failed"] and custom["frames"] == 3
            await click('[data-view="front"]')
            neutral = await obj()
            await click("#expression")
            await page.locator('#status', has_text="表情预览").wait_for(timeout=30000)
            await snap("expression")
            await page.locator('#expression[aria-pressed="false"]').wait_for(timeout=12000)
            assert np.array_equal(neutral, await obj())
            await click('[data-tab="teeth"]')
            await click("#expression")
            await page.locator('#status', has_text="表情预览").wait_for(timeout=30000)
            await page.keyboard.press("Escape")
            assert await page.locator("#expression").get_attribute("aria-pressed") == "false"
            assert np.array_equal(neutral, await obj())
            assert (await call("studio_status"))["revision"] == revision
            await update(values={"landmark/mouth_upper.philtrum/z": None}, appearance={"crown/tooth_length": None})
        await click('[data-tab="eyes"]')
        await update(appearance={"eye_l/iris": "#56839c", "eye_r/iris": "#56839c"})
        await snap("eyes")
        if profile == "smal":
            assert not await page.locator('[data-tab="teeth"]').is_visible()
            continue
        await click('[data-tab="teeth"]')
        await snap("teeth")
        await update(appearance={"bite/upper_shift": -1, "bite/lower_shift": 1, "bite/overbite": 1,
                                 "crown/tooth_length": 1, "crown/polycanine": 1})
        exported = await call("studio_export", revision=state["revision"])
        expected = np.array([line.split()[1:] for line in Path(exported["teeth"]["oral"]).read_text().splitlines()
                             if line.startswith("v ")], float)
        before = await obj()
        await click("#tongue")
        await page.locator("#archGap").press("End")
        await click('[data-view="free"]')
        await snap("oral")
        after = await obj()
        assert np.array_equal(before, after)
        max_error = float(np.max(abs(expected-after))*1000)
        assert max_error < .002, max_error
        assert (await call("studio_status"))["revision"] == state["revision"]
        await click('[data-area="look"]')
        await page.locator("#regions").select_option("lips")
        await update(appearance={"hair/style": 1, "skin/base": "#cc9478", "brows/thickness": .8,
                                 "lips/color": "#9d3d47", "lips/opacity": .7, "cheeks/opacity": .35})
        await snap("makeup")
    assert not errors, errors
    return dict(images=images, dental_export_mm=max_error, expression=expression)


async def browser_check(args, call, state, route=None):
    from playwright.async_api import async_playwright
    async with async_playwright() as driver:
        browser = await driver.chromium.launch(channel="msedge" if sys.platform == "win32" else None,
                                               args=["--enable-unsafe-swiftshader"])
        try:
            page = await browser.new_page(viewport=dict(width=1440, height=900))
            if route:
                await page.route("**/*", route)
            if args.screenshots:
                args.screenshots.mkdir(parents=True, exist_ok=True)
            if getattr(args, "materials", False):
                return await material_check(page, call, state, args.screenshots)
            return await exercise(page, call, state, args.screenshots, args.gestures)
        finally:
            await browser.close()


@contextmanager
def offline_studio(directory):
    """Use the real Studio routes and MCP handlers without touching the live document or opening a port."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    from openhuman.rigger.character_editor import CharacterEditor
    from openhuman.studio_app import mcp_server as bridge
    from openhuman.studio_app.server import create_app

    async def call(name, **kwargs):
        return await asyncio.to_thread(getattr(bridge, name), **kwargs)

    async def route(handler):
        request = handler.request
        if urlsplit(request.url).netloc != "127.0.0.1:8080":
            await handler.abort()
            return
        res = await asyncio.to_thread(client.request, request.method, request.url, content=request.post_data_buffer,
                                      headers={"content-type": request.headers.get("content-type", "application/json")})
        await handler.fulfill(status=res.status_code, headers={"content-type": res.headers.get("content-type", "")},
                              body=res.content)

    with TemporaryDirectory() as tmp:
        app = create_app(CharacterEditor(), Path(tmp), metacha_dir=directory)
        with TestClient(app, base_url="http://127.0.0.1:8080/api/") as client, patch.object(bridge, "client", client):
            yield call, route


async def isolated(args):
    with offline_studio(args.isolated) as (call, route):
        return await browser_check(args, call, await call("studio_status"), route)


async def main(args):
    if args.isolated:
        return await isolated(args)
    params = StdioServerParameters(command=sys.executable, args=["-m", "openhuman.studio_app.mcp_server"])
    async with stdio_client(params) as pipes, ClientSession(*pipes) as session:
        await session.initialize()

        async def call(name, **arguments):
            result = await session.call_tool(name, arguments)
            if result.isError:
                raise RuntimeError(result.content[0].text)
            return result.structuredContent

        state = await call("studio_status")
        if not (args.exercise or args.gestures):
            return dict(tools=[t.name for t in (await session.list_tools()).tools], state=state)
        return await browser_check(args, call, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated", type=Path, help="离线验证指定模型目录。使用相同的页面与工具处理函数，不占用端口或修改在线角色")
    parser.add_argument("--exercise", action="store_true", help="在空闲的 Studio 上切换 ANny、SMAL，编辑并重载模型")
    parser.add_argument("--gestures", action="store_true", help="同时验证滑条、区域手柄、细点拖动、镜像与撤销")
    parser.add_argument("--screenshots", type=Path, help="保存两套模型的浏览器截图")
    parser.add_argument("--materials", action="store_true", help="在隔离实例比对多光照、头发、眼睛、口腔和导出")
    options = parser.parse_args()
    if options.materials and (not options.isolated or not options.screenshots):
        parser.error("--materials 需要 --isolated 和 --screenshots")
    print(json.dumps(asyncio.run(main(options)), ensure_ascii=False))
