# Screenshots and a frame sequence of the live app, driven by replayed test-set sensor data.
import asyncio, json, sys, os
from playwright.async_api import async_playwright
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
OUT = "/tmp/har/video/shots"; os.makedirs(OUT, exist_ok=True)
stream = json.load(open("/tmp/har/video/stream.json"))
FEED = """(async (rows) => {
  for (const r of rows) {
    const e = new Event('devicemotion');
    Object.defineProperty(e, 'accelerationIncludingGravity', {value: {x: r[0], y: r[1], z: r[2]}});
    Object.defineProperty(e, 'rotationRate', {value: {beta: r[3], gamma: r[4], alpha: r[5]}});
    window.dispatchEvent(e);
    await new Promise(res => setTimeout(res, 20));
  }
})"""
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        phone = await b.new_page(viewport={"width": 412, "height": 860}, device_scale_factor=2, is_mobile=True, has_touch=True)
        await phone.goto(URL); await phone.wait_for_timeout(1500)
        await phone.screenshot(path=f"{OUT}/01_live_start.png")
        await phone.click("#startBtn"); await phone.wait_for_timeout(300)
        frame = 0
        for act in ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]:
            task = asyncio.ensure_future(phone.evaluate(FEED, stream[act]))
            for k in range(12):                       # ~10 s per activity, a frame every ~0.85 s
                await phone.wait_for_timeout(850)
                await phone.screenshot(path=f"{OUT}/live_{frame:03d}.png"); frame += 1
            await task
            await phone.screenshot(path=f"{OUT}/02_live_{act.lower()}.png")
        await phone.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        await phone.screenshot(path=f"{OUT}/03_live_sensor_check.png", full_page=True)
        desk = await b.new_page(viewport={"width": 1280, "height": 900})
        await desk.goto(URL); await desk.wait_for_timeout(1500)
        await desk.screenshot(path=f"{OUT}/04_desktop_live_tab.png")
        await desk.click("text=Try a sample"); await desk.wait_for_timeout(500)
        for i, act in enumerate(["Walking", "Sitting", "Lying"]):
            await desk.click(f"#sampleBtns button:has-text('{act}')"); await desk.wait_for_timeout(400)
            await desk.screenshot(path=f"{OUT}/05_sample_{act.lower()}.png", full_page=True)
        csv = "/tmp/har/video/demo_upload.csv"
        rows = ["ax,ay,az,gx,gy,gz"]
        import numpy as np
        for act in ["Walking", "Standing"]:
            for r in stream[act]:
                ax, ay, az, gb, gg, ga = r
                rows.append(",".join(f"{v:.5f}" for v in [ay / 9.80665, -ax / 9.80665, az / 9.80665, gg / 57.29578, -gb / 57.29578, ga / 57.29578]))
        open(csv, "w").write("\n".join(rows))
        await desk.set_input_files("#csvFile", csv); await desk.wait_for_timeout(800)
        await desk.screenshot(path=f"{OUT}/06_upload.png", full_page=True)
        await desk.click("text=Results & About"); await desk.wait_for_timeout(1500)
        await desk.screenshot(path=f"{OUT}/07_results.png", full_page=True)
        await b.close()
asyncio.run(main())
