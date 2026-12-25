"""Read the live MCP status, optionally compare browser edits with one MCP batch."""
import argparse
import asyncio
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


async def exercise(page, call, original, screenshots=None):
    if original["values"] or original["preset"] != "mean" or not original["symmetric"]:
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
    results = {}
    try:
        for profile, limb in (("anny", "upperarm_l"), ("smal", "fore_upper_l")):
            if profile != state["profile"]:
                await change("studio_edit", profile=profile, reset=True)
            values = {"shape/chest/0": .12, f"joint/{limb}/0": .15, "face/nose_tip/scale": .02}
            test = await call("studio_edit", revision=state["revision"], values=values, preview=True)
            assert test["preview"] and (await call("studio_status"))["revision"] == state["revision"]
            writes.clear()
            for name, value in values.items():
                kind, region, mode = name.split("/")
                tab = "face" if kind == "face" else "body"
                await page.locator(f'[data-tab="{tab}"]').click()
                await page.locator(f'[data-region="{region}"]').click()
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
    finally:
        # Only restore a revision observed by this test. Never overwrite a concurrent edit.
        if state["revision"] != original["revision"]:
            await change("studio_edit", profile=original["profile"], reset=True)
    return dict(pid=state["pid"], models=results, restored=state["profile"])


async def main(args):
    params = StdioServerParameters(command=sys.executable, args=["-m", "openhuman.studio_app.mcp_server"])
    async with stdio_client(params) as pipes, ClientSession(*pipes) as session:
        await session.initialize()

        async def call(name, **arguments):
            result = await session.call_tool(name, arguments)
            if result.isError:
                raise RuntimeError(result.content[0].text)
            return result.structuredContent

        state = await call("studio_status")
        if not args.exercise:
            return dict(tools=[t.name for t in (await session.list_tools()).tools], state=state)
        from playwright.async_api import async_playwright
        async with async_playwright() as driver:
            browser = await driver.chromium.launch(channel="msedge" if sys.platform == "win32" else None,
                                                   args=["--enable-unsafe-swiftshader"])
            try:
                page = await browser.new_page(viewport=dict(width=1440, height=900))
                return await exercise(page, call, state, args.screenshots)
            finally:
                await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise", action="store_true", help="在空闲的 Studio 上切换 ANny、SMAL，编辑并重载模型")
    parser.add_argument("--screenshots", type=Path, help="保存两套模型的浏览器截图")
    print(json.dumps(asyncio.run(main(parser.parse_args())), ensure_ascii=False))
