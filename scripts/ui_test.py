"""Headless-browser smoke test of the web UI (dev tool; needs `pip install playwright` + Chrome)."""
import asyncio
import json
from pathlib import Path
import sys

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8011/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp"


async def check_mixed(pg):
    """With --sim, execute the same hand-built design that was saved and imported."""
    await pg.wait_for_selector('#materialRow:visible')
    await pg.wait_for_selector('#verdict.ok')
    async def save_design():
        async with pg.expect_download() as download:
            await pg.click('#saveBtn')
        path = Path(await (await download.value).path())
        return path, json.loads(path.read_text())
    _, original = await save_design()
    assert original['name'] and original['blocks']
    await pg.click('#clearBtn')
    await pg.click('#undoBtn')
    assert (await save_design())[1] == original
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
    expected = [('thin', 'flat', 0, 5), ('thick', 'flat', 0, 10)]
    rollout = '--sim' in sys.argv
    if rollout:
        # A crossed thin cap on the thick base, plus an upright and a block on edge.
        for kind, tool, dx, dy in [('thin', 'f', 65, 0), ('thin', 'u', -100, 125),
                                   ('thick', 's', 115, 135)]:
            await pg.select_option('#material', kind)
            await pg.locator('#three').focus()
            await pg.keyboard.press(tool)
            if tool == 'f':
                await pg.keyboard.press('r')
            await pg.mouse.move(cx + dx, cy + dy)
            await pg.mouse.click(cx + dx, cy + dy)
        expected += [('thin', 'flat', 90, 25), ('thin', 'upright', 90, 25), ('thick', 'side', 90, 12.5)]
    await pg.keyboard.press('Escape')
    await pg.wait_for_function("n => document.querySelector('#verdict.ok')?.innerText.includes(n + ' blocks')",
                               arg=len(expected))
    blocks_file, saved = await save_design()
    assert saved['name'] == '', saved
    blocks = saved['blocks']
    assert [(b['kind'], b['orient'], b['yaw'], b['z']) for b in blocks] == expected, blocks
    await pg.click('#clearBtn')
    await pg.set_input_files('#fileIn', blocks_file)
    await pg.wait_for_function("n => document.querySelector('#verdict.ok') && document.querySelectorAll('#labels div').length === n",
                               arg=len(expected))
    if rollout:
        await pg.click('#toSimBtn')
        await pg.fill('#simBlocks', str(len(blocks)))
        await pg.select_option('#simStockPose', 'flat')
        async with pg.expect_response(lambda res: res.url.endswith('/api/sim/start')) as started:
            await pg.click('#simRun')
        response = await started.value
        assert response.ok and response.request.post_data_json['structure'] == saved
        job_id = (await response.json())['job']
        async def finished_job():
            while True:
                job = await (await pg.request.get(URL.rstrip('/') + '/api/job')).json()
                assert job['id'] == job_id, job
                if job['state'] != 'running':
                    return job
                await asyncio.sleep(1)
        job = await asyncio.wait_for(finished_job(), timeout=300)
        assert job['state'] == 'done', job.get('error')
        poses = job['result']['placement']
        assert [p['block'] for p in poses] == [b['id'] for b in blocks], poses
        assert all(p['ok'] and p['pos_mm'] < 6 and p['ang_deg'] < 8 for p in poses), poses
        await pg.wait_for_selector('#simStatus.ok')
        assert await pg.locator('#simResult table tr').count() == len(blocks) + 1
        print(f"manual mixed rollout from flat stock ({job_id})", poses)
        await pg.click('#tabs [data-tab=design]')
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


async def check_calib_status(pg):
    """Exercise the Step 4 controls and the messages from the normal job poller."""
    reason = "The observed table and tag disagree in height (table minus marker: -8.2, -8.0 mm; limit ±4 mm)."
    job = {"id": "calib-test", "kind": "calib", "title": "camera calibration", "state": "running",
           "log": [], "log_next": 0, "elapsed": 74., "progress": {"stage": "table"}, "result": None, "error": ""}
    await pg.route('**/api/job?*', lambda route: route.fulfill(json=job))
    await pg.route('**/api/real/calib/handeye', lambda route: route.fulfill(json={"job": job["id"]}))
    await pg.click('#tabs [data-tab=robot]')
    await pg.fill('#tagSize', '148.4')
    assert await pg.locator('#tagSize').evaluate('e => e.checkValidity()')
    async with pg.expect_request('**/api/real/calib/handeye') as started:
        await pg.click('#calibBtn')
    assert (await started.value).post_data_json["tag_size_mm"] == 148.4
    await pg.wait_for_function("document.querySelector('#calibInfo').textContent.includes('Checking the tabletop')")
    job.update(state="failed", error=reason)
    await pg.wait_for_function("document.querySelector('#calibInfo').textContent.includes('Pack latest task')")
    note = pg.locator('#calibInfo')
    assert await note.is_visible() and reason in await note.inner_text()
    assert await note.evaluate("""n => {
      const b = document.querySelector('#calibBtn');
      return n.closest('.sec') === b.closest('.sec') && n.getBoundingClientRect().top >= b.getBoundingClientRect().bottom;
    }""")
    async def bundle(route):
        scope = route.request.post_data_json["scope"]
        await route.fulfill(json={"url": "/runs/test.zip", "path": "/runs/test.zip", "size_mb": 1.2,
                                  "session": "session-test", "job": "calib-test" if scope == "latest_job" else None})
    await pg.route('**/api/real/bundle', bundle)
    for button, scope, label in (('#bundleBtn', 'latest_job', 'calib-test'),
                                 ('#sessionBundleBtn', 'session', 'session-test')):
        async with pg.expect_request('**/api/real/bundle') as packed:
            await pg.click(button)
        assert (await packed.value).post_data_json == {"scope": scope}
        await pg.wait_for_function("s => document.querySelector('#bundleInfo a')?.textContent.includes(s)", arg=label)
    print("PASS: Step 4 shows the measured failure and the two ZIP buttons request their displayed scope")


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
            scan_status = {"scan": {"job": "scan-A", "time": 1796679200, "count": 7, "counts": {"thin": 5, "thick": 2},
                                    "age": 132, "detections": [], "inventory": snapshot}}
            async def status(route):
                res = await route.fetch()
                st = await res.json()
                st.update(connected=True, gripper_closed=observed_states[-1] if observed_states else None,
                          **scan_status)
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
                "log_next": 0, "elapsed": 184.8, "error": "only 4 usable thin blocks", "result": {"ok": False},
                "progress": {"inventory": current, "camera_views": {
                    "check": {"attempts": 6, "wall_s": 14.4}, "look at the build corner marker": {"attempts": 1, "wall_s": 3.1}},
                    "release_height": {
                    "release_site": 2, "expected_open_z_mm": -126.5, "measured_z_mm": -126.4, "contact_z_mm": -127.2}}}
            await pg.route('**/api/job?*', lambda route: route.fulfill(json=job))
        await pg.goto(URL)
        await pg.wait_for_timeout(1800)
        if "--calib-status" in sys.argv:
            await check_calib_status(pg)
            assert not errs, errs
            await b.close()
            return
        if "--release-height" in sys.argv:
            await pg.click('#tabs [data-tab=robot]')
            await pg.click('#releaseControls summary')
            await pg.fill('#trimTable', '-1.5')
            await pg.fill('#trimStack', '0.5')
            await pg.click('#saveReleaseTrim')
            await pg.wait_for_function("document.querySelector('#releaseTrimNote').textContent.includes('Run the simulation')")
            await pg.reload()
            await pg.click('#tabs [data-tab=robot]')
            await pg.click('#releaseControls summary')
            assert await pg.input_value('#trimTable') == '-1.5'
            assert await pg.input_value('#trimStack') == '0.5'
            await pg.fill('#trimTable', '-10')
            assert not await pg.locator('#trimTable').evaluate('e => e.checkValidity()')
            await pg.fill('#trimTable', '0')
            await pg.fill('#trimStack', '0')
            await pg.click('#saveReleaseTrim')
            await pg.wait_for_function("document.querySelector('#releaseTrimNote').textContent.includes('Run the simulation')")
            assert not errs, errs
            print("PASS: release adjustments saved, restored, bounded and reset")
            await b.close()
            return
        if "--lab-status" in sys.argv:
            await pg.click('#tabs [data-tab=robot]')
            await pg.wait_for_selector('#confirmGripOpen:visible')
            assert await pg.is_disabled('#gripToggle')
            assert 'unknown' == await pg.inner_text('#gripState')
            assert 'thin 5 scanned' in await pg.inner_text('#scanInfo')
            assert 'thin 4 available / 5 needed' in await pg.inner_text('#runInventory')
            failed = await pg.inner_text('#realResult')
            assert job['error'] in failed and 'use ③ Execute with the same design' in failed
            height = await pg.inner_text('#openingHeight')
            assert 'block #2' in height and 'measured -126.4 mm' in height and 'contact -127.2 mm' in height
            await pg.click('#confirmGripOpen')
            await pg.wait_for_function("document.querySelector('#gripState').textContent === 'open'")
            assert observed_states == [False], observed_states
            await pg.route('**/api/real/execute', lambda route: route.fulfill(
                status=409, json={"detail": "Simulate this design first."}))
            pg.once('dialog', lambda dialog: dialog.accept())
            async with pg.expect_response('**/api/real/execute'):
                await pg.click('#execBtn')
            await pg.wait_for_function("document.querySelector('#log').textContent.includes('Simulate this design first.')")
            assert await pg.inner_text('#realResult') == failed
            job.update(state="done", error="", result={"ok": True, "report": {"robot_time": 103, "verify": {"blocks": [
                {"block": 2, "status": "occluded", "pose_verified": False, "offset_mm": [8, 6]},
                {"block": 5, "status": "ok", "pose_verified": False, "top_dz_mm": 6, "height_referenced": False},
                {"block": 4, "status": "ok", "pose_verified": True, "offset_mm": [0, 1.2],
                 "yaw_error_deg": -1.8, "top_dz_mm": -0.4, "top_tilt_deg": 0.7, "height_referenced": True},
                {"block": 0, "status": "ok", "pose_verified": False, "decision_view": 2, "views": [
                    {"offset_mm": [9, 0], "yaw_error_deg": 4}, {"offset_mm": [2, 0], "yaw_error_deg": 1},
                    {"offset_mm": [1.5, 2], "yaw_error_deg": 0.6}]}]}}})
            await pg.reload()
            await pg.click('#tabs [data-tab=robot]')
            await pg.wait_for_function("document.querySelector('#realResult').textContent.includes('Covered at final check: #2')")
            timing = await pg.text_content('#realResult')
            assert "Execution elapsed 185 s" in timing and "18 s · dedicated corner-marker visits: 1" in timing
            assert 'use ③ Execute with the same design' not in timing
            assert "full pose unmeasured: #5" in await pg.text_content('#realResult')
            await pg.click('#realResult summary')
            assert await pg.locator('#realResult li').all_inner_texts() == [
                "#0 · XY 2.5 mm · yaw 0.6°", "#4 · XY 1.2 mm · yaw 1.8° · top ΔZ -0.4 mm · top tilt 0.7°"]
            await pg.route('**/api/real/scan', lambda route: route.fulfill(json={"job": "scan-test"}))
            await pg.route('**/api/sim/start', lambda route: route.fulfill(json={"job": "twin-test"}))
            await pg.fill('#realSpeed', '25')
            await pg.wait_for_selector('#verdict.ok', state='attached')
            async with pg.expect_request('**/api/real/scan') as scanned:
                await pg.click('#scanBtn')
            scan = (await scanned.value).post_data_json
            assert scan["speed"] == .25 and scan["structure"]["blocks"], scan
            job.update(id="twin-test", kind="sim", state="failed", error="No feasible grasp", progress={},
                       result={"ok": False, "twin": True, "stock_source": {"source": "scan", "count": 7,
                               "scan_job": "scan-A", "scanned_at": scan_status["scan"]["time"]}})
            async with pg.expect_request('**/api/sim/start') as simulated:
                await pg.click('#twinBtn')
            twin = (await simulated.value).post_data_json
            assert twin["speed"] == .25 and twin["structure"] == scan["structure"], twin
            assert twin["source"] == "scan" and twin["scan_job"] == "scan-A" and twin["record_video"] is False, twin
            assert not {"seed", "blocks", "stock_pose"}.intersection(twin), twin
            assert not await pg.locator('#simBlocks').is_visible() and not await pg.locator('#simStockPose').is_visible()
            await pg.wait_for_function("document.querySelector('#simStatus').textContent.includes('Used Step 7 table scan')")
            await pg.uncheck('#simTwin')
            assert 'Used Step 7 table scan' in await pg.inner_text('#simStatus')
            await pg.fill('#simSeed', '19')
            await pg.fill('#simBlocks', '8')
            await pg.select_option('#simStockPose', 'side')
            job.update(id="generated-test", result={"ok": False, "twin": False, "stock_source": {
                       "source": "random", "count": 8, "starting_poses": "side", "seed": 19}})
            async with pg.expect_request('**/api/sim/start') as generated:
                await pg.click('#simRun')
            params = (await generated.value).post_data_json
            assert (params["source"], params["stock_pose"], params["seed"], params["blocks"]) == ("random", "side", 19, 8)
            assert "scan_job" not in params and params["structure"] == twin["structure"]
            await pg.wait_for_function("document.querySelector('#simStatus').textContent.includes('seed 19')")
            await pg.check('#simTwin')
            assert 'Used generated stock' in await pg.inner_text('#simStatus')
            latest_scan = dict(scan_status["scan"], job="scan-B", time=1796679700, count=8, counts={"thin": 6, "thick": 2})
            starts = []
            async def replaced_snapshot(route):
                starts.append(route.request.post_data_json["scan_job"])
                if len(starts) == 1:
                    scan_status["scan"] = latest_scan
                    await route.fulfill(status=409, json={"detail": "The Step 7 scan changed."})
                    return
                job.update(id="twin-retry", result={"ok": False, "twin": True, "stock_source": {
                           "source": "scan", "count": 8, "scan_job": "scan-B", "scanned_at": latest_scan["time"]}})
                await route.fulfill(json={"job": "twin-retry"})
            await pg.route('**/api/sim/start', replaced_snapshot)
            await pg.click('#simRun')
            await pg.wait_for_function("document.querySelector('#simStatus').textContent.includes('The Step 7 scan changed.')")
            await pg.wait_for_function("document.querySelector('#simScanSummary').textContent.includes('thin 6 scanned')")
            assert starts == ["scan-A"] and await pg.is_checked('#simTwin')
            await pg.click('#simRun')
            await pg.wait_for_function("document.querySelector('#simStatus').textContent.includes('Simulation failed')")
            assert starts == ["scan-A", "scan-B"]
            errs = [message for message in errs if 'status of 409 (Conflict)' not in message]
            await pg.click('#tabs [data-tab=design]')
            validation = asyncio.Event()
            async def delay_validation(route):
                await validation.wait()
                await route.continue_()
            await pg.route('**/api/validate', delay_validation)
            async with pg.expect_request('**/api/validate') as checking:
                await pg.get_by_role("button", name="Gate with crest (4)", exact=True).click()
            gate = (await checking.value).post_data_json["structure"]
            await pg.click('#tabs [data-tab=robot]')
            try:
                async with pg.expect_request('**/api/real/scan') as rescanned:
                    await pg.click('#scanBtn')
                assert (await rescanned.value).post_data_json["structure"] == gate
            finally:
                validation.set()
            await pg.click('#tabs [data-tab=sim]')
            for kind in {b["kind"] for b in gate["blocks"]}:
                n = sum(b["kind"] == kind for b in gate["blocks"])
                assert f"{kind} {scan_status['scan']['counts'][kind]} scanned / {n} in current design" in await pg.inner_text('#simScanSummary')
            reason = "corner-marker measurements from the two wrist headings disagree"
            scan_status.update(scan=None, scan_error=reason)
            await pg.click('#tabs [data-tab=robot]')
            await pg.wait_for_function("reason => document.querySelector('#scanInfo').textContent.includes(reason)", arg=reason)
            await pg.click('#tabs [data-tab=sim]')
            assert await pg.is_checked('#simTwin') and await pg.is_disabled('#simRun')
            assert 'unavailable' in await pg.inner_text('#simScanSummary')
            await pg.uncheck('#simTwin')
            assert await pg.is_enabled('#simRun') and await pg.input_value('#simSeed') == '19'
            await pg.reload()
            await pg.click('#tabs [data-tab=robot]')
            await pg.wait_for_function("reason => document.querySelector('#scanInfo').textContent.includes(reason)", arg=reason)
            assert not errs, errs
            print("PASS: lab status, wrist measurements, scanned and generated simulations, changed and unavailable scans")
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
