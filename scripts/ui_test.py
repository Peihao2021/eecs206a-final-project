"""Headless-browser smoke test of the web UI (dev tool; needs `pip install playwright` + Chrome)."""
import asyncio
import json
from pathlib import Path
import sys

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8011/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp"


async def check_mixed(pg):
    """Place both thicknesses through the canvas and round-trip exactly those blocks through a file."""
    await pg.wait_for_selector('#materialRow:visible')
    await pg.click('#clearBtn')
    await pg.click('#viewBar button[data-view=top]')
    await pg.wait_for_timeout(200)
    box = await pg.locator('#three').bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    await pg.keyboard.press('f')
    for kind, offset in [('thin', -65), ('thick', 65)]:
        await pg.select_option('#material', kind)
        await pg.locator('#three').focus()
        await pg.mouse.move(cx + offset, cy)
        await pg.mouse.click(cx + offset, cy)
    await pg.keyboard.press('Escape')
    await pg.wait_for_function("document.querySelector('#verdict').innerText.includes('2 blocks')")
    async with pg.expect_download() as download:
        await pg.click('#saveBtn')
    blocks_file = Path(await (await download.value).path())
    blocks = json.loads(blocks_file.read_text())['blocks']
    assert [(b['kind'], b['z']) for b in blocks] == [('thin', 5), ('thick', 10)], blocks
    await pg.click('#clearBtn')
    await pg.set_input_files('#fileIn', blocks_file)
    await pg.wait_for_function("document.querySelector('#verdict').innerText.includes('Buildable') && document.querySelectorAll('#labels div').length === 2")
    # A user may restart their manual design while an agent's request is still in flight.
    requested, finish = asyncio.Event(), asyncio.Event()
    async def delayed_agent(route):
        requested.set()
        await finish.wait()
        await route.fulfill(json={"ok": True, "structure": {"name": "Mixed pair", "blocks": blocks},
                                  "info": {"model": "offline", "rounds": 1}})
    await pg.route('**/api/agent', delayed_agent)
    await pg.click('#agentBtn')
    await asyncio.wait_for(requested.wait(), timeout=5)
    await pg.click('#clearBtn')
    finish.set()
    await pg.wait_for_function("!document.querySelector('#agentBtn').disabled")
    assert await pg.locator('#labels div').count() == 0
    print('mixed manual design: thin/thick clicks, support heights, file round trip and edits during agent generation passed')

async def check_areas(pg):
    """Use the real workspace endpoints of test_workspace_editor.py --serve on a simulated wrist."""
    await pg.click('#tabs [data-tab=robot]')
    await pg.click('#areaEdit')
    await pg.wait_for_selector('#areaCanvas:visible')
    async def value(id):
        return float(await pg.input_value('#' + id))
    snap = await pg.evaluate("fetch('/api/real/workspace/editor').then(r=>r.json())")
    rect = await pg.locator('#areaCanvas').bounding_box()
    H = snap["projection"]
    def screen(x, y):
        u, v, w = [r[0]*x+r[1]*y+r[2] for r in H]
        scale = min(rect["width"]/snap["width"],rect["height"]/snap["height"])
        return (rect["x"]+(rect["width"]-scale*snap["width"])/2+scale*u/w,
                rect["y"]+(rect["height"]-scale*snap["height"])/2+scale*v/w)
    await pg.click('input[name=area][value=supply]')
    await pg.fill('#areaX', '500')
    await pg.fill('#areaY', '15')
    await pg.fill('#areaYaw', '0')
    async def drag(a, b):
        await pg.mouse.move(*screen(*a))
        await pg.mouse.down()
        await pg.mouse.move(*screen(*b), steps=5)
        await pg.mouse.up()
    await drag((.50,.015), (.51,.03))
    assert abs(await value('areaX')-510)<1 and abs(await value('areaY')-30)<1 and await value('areaYaw')==0
    arm = .34 * snap["areas"]["supply"]["size"][0]
    await drag((.51+arm,.03), (.51,.03+arm))
    assert abs(await value('areaYaw')-90)<1 and abs(await value('areaX')-510)<1 and abs(await value('areaY')-30)<1
    await pg.click('#areaTurnLeft')
    assert abs(await value('areaYaw')-85)<1
    await pg.click('#areaSave')
    await pg.wait_for_selector('#areaCanvas',state='hidden')
    saved=await pg.evaluate("fetch('/api/real/status').then(r=>r.json()).then(s=>s.workspace.supply)")
    assert abs(saved["yaw_deg"]-85)<1 and abs(saved["center"][0]-.510)<.001
    await pg.click('#areaEdit')
    await pg.wait_for_selector('#areaCanvas:visible')
    await pg.fill('#areaX','600')
    await pg.click('#areaCancel')
    persisted=await pg.evaluate("fetch('/api/real/status').then(r=>r.json()).then(s=>s.workspace.supply)")
    assert persisted == saved
    print("PASS: drag translation, rotate handle, 5-degree nudge, Save and Cancel on the tilted simulated table")


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True,
                                    args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 1500, "height": 900})
        errs = []
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        if "--lab-status" in sys.argv:
            snapshot = {"by_kind": {"thin": {"available": 5, "poses": {"flat": 1, "upright": 4}, "needed": 5}}}
            current = {"by_kind": {"thin": {"available": 4, "poses": {"upright": 4}, "needed": 5}}}
            observed_states = []
            async def status(route):
                res = await route.fetch()
                st = await res.json()
                st.update(connected=True, gripper_closed=observed_states[-1] if observed_states else None,
                          scan={"count": 5, "age": 132, "detections": [], "inventory": snapshot})
                await route.fulfill(json=st)
            async def set_grip(route):
                payload = route.request.post_data_json
                assert payload["action"] == "set"
                observed_states.append(payload["closed"])
                await route.fulfill(json={"ok": True})
            await pg.route('**/api/real/status', status)
            await pg.route('**/api/real/gripper', set_grip)
            job = {
                "id": "lab-run", "title": "real robot execution", "kind": "real", "state": "failed", "log": [],
                "log_next": 0, "error": "only 4 usable thin blocks", "result": {"ok": False},
                "progress": {"inventory": current}}
            await pg.route('**/api/job?*', lambda route: route.fulfill(json=job))
        await pg.goto(URL)
        await pg.wait_for_timeout(1800)
        if "--lab-status" in sys.argv:
            await pg.click('#tabs [data-tab=robot]')
            await pg.wait_for_selector('#confirmGripOpen:visible')
            assert await pg.is_disabled('#gripToggle')
            assert 'unknown' == await pg.inner_text('#gripState')
            assert 'thin 5 available / 5 needed' in await pg.inner_text('#scanInfo')
            assert 'thin 4 available / 5 needed' in await pg.inner_text('#runInventory')
            await pg.click('#confirmGripOpen')
            await pg.wait_for_function("document.querySelector('#gripState').textContent === 'open'")
            assert observed_states == [False], observed_states
            job.update(state="done", error="", result={"ok": True, "report": {"robot_time": 103, "verify": {"blocks": [
                {"block": 2, "status": "occluded", "pose_verified": False},
                {"block": 5, "status": "ok", "pose_verified": False}]}}})
            await pg.reload()
            await pg.wait_for_function("document.querySelector('#realResult').textContent.includes('Covered at final check: #2')")
            assert "full pose unmeasured: #5" in await pg.text_content('#realResult')
            assert not errs, errs
            print("PASS: saved vs execution inventory, unknown gripper and observed open state")
            await b.close()
            return
        if "--areas" in sys.argv:
            await check_areas(pg)
            assert not errs, errs
            await b.close()
            return
        if "--mixed" in sys.argv:
            await check_mixed(pg)
            assert not errs, errs
            await b.close()
            return
        n0 = await pg.evaluate("document.querySelectorAll('#labels div').length")
        # --- clear, then build by clicking: two uprights + a flat on top
        await pg.click("#clearBtn")
        box = await pg.locator("#three").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        await pg.click("#viewBar button[data-view=top]")
        await pg.wait_for_timeout(300)
        await pg.keyboard.press("u")
        await pg.keyboard.press("r")
        await pg.mouse.move(cx - 40, cy)
        await pg.mouse.click(cx - 40, cy)
        await pg.mouse.move(cx + 40, cy)
        await pg.mouse.click(cx + 40, cy)
        await pg.keyboard.press("f")
        await pg.mouse.move(cx, cy)
        await pg.mouse.click(cx, cy)
        await pg.keyboard.press("Escape")
        await pg.wait_for_timeout(900)
        n1 = await pg.evaluate("document.querySelectorAll('#labels div').length")
        v1 = (await pg.inner_text("#verdict")).replace("\n", " | ")
        await pg.click("#viewBar button[data-view=iso]")
        await pg.wait_for_timeout(400)
        await pg.screenshot(path=f"{OUT}/ui_1_built.png")
        # --- drag the flat block (top-most) away, undo
        await pg.click("#viewBar button[data-view=top]")
        await pg.wait_for_timeout(300)
        await pg.mouse.move(cx, cy)
        await pg.mouse.down()
        await pg.mouse.move(cx + 30, cy + 60, steps=6)
        await pg.mouse.move(cx + 60, cy + 120, steps=6)
        await pg.mouse.up()
        await pg.wait_for_timeout(700)
        v2 = (await pg.inner_text("#verdict")).replace("\n", " | ")
        await pg.click("#undoBtn")
        await pg.wait_for_timeout(600)
        v3 = (await pg.inner_text("#verdict")).replace("\n", " | ")
        # --- random + preset
        await pg.select_option("#randN", "4")
        await pg.click("#randBtn")
        await pg.wait_for_function("""() => !document.querySelector('#randBtn').disabled &&
            document.querySelectorAll('#labels div').length >= 2 &&
            document.querySelector('#verdict').innerText.includes('✓ Buildable')""", timeout=60000)
        n_rand = await pg.evaluate("document.querySelectorAll('#labels div').length")
        v_rand = (await pg.inner_text("#verdict")).replace("\n", " | ")[:60]
        await pg.click("#viewBar button[data-view=iso]")
        await pg.wait_for_timeout(300)
        await pg.screenshot(path=f"{OUT}/ui_2_random.png")
        await pg.click("#presets button:last-child")
        await pg.wait_for_timeout(1200)
        await pg.screenshot(path=f"{OUT}/ui_3_temple.png")
        print(f"initial labels {n0}; after manual build {n1}: {v1[:70]}")
        print(f"after drag: {v2[:90]}")
        print(f"after undo: {v3[:60]}")
        print(f"random: {n_rand} blocks: {v_rand}")
        if "--sim" in sys.argv:
            async with pg.expect_response(lambda response: response.url.endswith("/api/validate")):
                await pg.click("#presets button:nth-child(2)")
            await pg.wait_for_selector("#verdict.ok")
            await pg.click("#toSimBtn")
            await pg.click("#simRun")
            await pg.wait_for_timeout(5000)
            await pg.screenshot(path=f"{OUT}/ui_4_sim_running.png")
            for _ in range(120):
                await pg.wait_for_timeout(1000)
                st = await pg.inner_text("#simStatus")
                if "succeeded" in st or "failed" in st or "Stopped" in st:
                    break
            await pg.wait_for_timeout(1500)
            await pg.screenshot(path=f"{OUT}/ui_5_sim_done.png")
            print("sim:", (await pg.inner_text("#simStatus")).replace("\n", " | "))
            assert "succeeded" in await pg.inner_text("#simStatus")
            print("video ready:", await pg.evaluate("document.querySelector('#simVideo').readyState"),
                  await pg.evaluate("document.querySelector('#simVideo').duration"))
            await pg.click("#toRobotBtn")
            await pg.wait_for_timeout(800)
            await pg.screenshot(path=f"{OUT}/ui_6_robot.png")
        print("console errors:", errs[:8])
        assert not errs, errs
        await b.close()


asyncio.run(main())
