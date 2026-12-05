"""Headless-browser smoke test of the web UI (dev tool; needs `pip install playwright` + Chrome)."""
import asyncio
import sys

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8011/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp"


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True,
                                    args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 1500, "height": 900})
        errs = []
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto(URL)
        await pg.wait_for_timeout(1800)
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
        blocks = await pg.evaluate("fetch('/api/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).then(()=>0).catch(()=>0)")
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
        await pg.click("#randBtn")
        await pg.wait_for_timeout(2500)
        n_rand = await pg.evaluate("document.querySelectorAll('#labels div').length")
        v_rand = (await pg.inner_text("#verdict")).replace("\n", " | ")[:60]
        await pg.click("#viewBar button[data-view=iso]")
        await pg.wait_for_timeout(300)
        await pg.screenshot(path=f"{OUT}/ui_2_random.png")
        await pg.click("#presets button:nth-child(7)")
        await pg.wait_for_timeout(1200)
        await pg.screenshot(path=f"{OUT}/ui_3_temple.png")
        print(f"initial labels {n0}; after manual build {n1}: {v1[:70]}")
        print(f"after drag: {v2[:90]}")
        print(f"after undo: {v3[:60]}")
        print(f"random: {n_rand} blocks: {v_rand}")
        if "--sim" in sys.argv:
            await pg.click("#presets button:nth-child(2)")
            await pg.wait_for_timeout(900)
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
            print("video ready:", await pg.evaluate("document.querySelector('#simVideo').readyState"),
                  await pg.evaluate("document.querySelector('#simVideo').duration"))
            await pg.click("#toRobotBtn")
            await pg.wait_for_timeout(800)
            await pg.screenshot(path=f"{OUT}/ui_6_robot.png")
        print("console errors:", errs[:8])
        await b.close()


asyncio.run(main())
