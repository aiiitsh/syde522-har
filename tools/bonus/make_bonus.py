"""Bonus PDF: screenshots of every ActivityLens feature + how each was built and checked."""
import os, base64, asyncio, csv, statistics as st
from playwright.async_api import async_playwright
S = "/tmp/har/video/shots"; G = "/tmp/har/bonus/gh"; OUT = "/tmp/har/bonus/SYDE522_Bonus_ActivityLens_App_Ahmed_Hesham_Desoky.pdf"
def img(p, w="100%", cls=""):
    return f'<img class="{cls}" style="width:{w}" src="data:image/png;base64,{base64.b64encode(open(p,"rb").read()).decode()}">'
rows = list(csv.DictReader(open("/tmp/har/repo/results/app_model_test.csv")))
f1 = [float(r["test_f1"]) for r in rows]; f1r = [float(r["test_f1_rotated"]) for r in rows]
n = [0]
def fig(body, cap):
    n[0] += 1; return f'<figure>{body}<figcaption><b>Figure B{n[0]}.</b> {cap}</figcaption></figure>'
acts = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
grid = "".join(f'<div>{img(f"{S}/02_live_{a}.png")}<div class="lab">{a.capitalize()}</div></div>' for a in acts)
gh = ""
if True:
    gh = '<h2>8. Published online</h2><p>The full project (code, notebooks, results, figures, paper, video and this file) is in a public GitHub repository, and the app is served by GitHub Pages straight from the <code>docs/</code> folder, so anyone can open it on a phone with no install.</p>' + \
         (fig(img(f"{G}/repo.png"), "The public repository github.com/aiiitsh/syde522-har.") if os.path.exists(f"{G}/repo.png") else "") + \
         (fig(img(f"{G}/site.png", "70%"), "The live site at aiiitsh.github.io/syde522-har, loaded from the internet.") if os.path.exists(f"{G}/site.png") else "")
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: Letter; margin: 18mm 16mm; }}
body {{ font-family: 'DejaVu Sans', Arial, sans-serif; font-size: 10.5pt; color:#1e293b; line-height:1.45 }}
h1 {{ font-size: 24pt; margin: 0 0 6px; color:#0f172a }} h2 {{ font-size: 15pt; color:#0369a1; border-bottom: 2px solid #bae6fd; padding-bottom:3px; margin-top:22px; break-after: avoid }}
.cover {{ text-align:center; padding-top: 120px; break-after: page }} .cover .who {{ font-size: 15pt; margin-top: 40px }} .cover .muted {{ color:#64748b }}
figure {{ margin: 12px 0; text-align:center; break-inside: avoid }} figcaption {{ font-size: 9pt; color:#475569; margin-top:4px; text-align:left }}
figure img {{ border:1px solid #cbd5e1; border-radius:6px }}
.grid {{ display:grid; grid-template-columns: repeat(6, 1fr); gap:6px }} .lab {{ font-size:8.5pt; text-align:center }}
.two {{ display:grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items:start }}
table {{ border-collapse: collapse; width:100%; font-size: 9.3pt }} th, td {{ border:1px solid #cbd5e1; padding:5px 6px; vertical-align: top; text-align:left }} th {{ background:#f1f5f9 }}
.pb {{ break-before: page }} code {{ font-size: 9pt; background:#f1f5f9; padding:0 3px }}
</style></head><body>
<div class="cover">
<div class="muted">SYDE 522: Fundamentals of Artificial Intelligence · Final Project · Bonus material</div>
<h1 style="margin-top:20px">ActivityLens</h1>
<div style="font-size:15pt">A live, in-browser human activity recognition app built from the project's models</div>
<div class="who"><b>Ahmed Hesham Desoky</b><br>ahdesoky@uwaterloo.ca</div>
<p class="muted" style="margin-top:30px">Live app: <b>https://aiiitsh.github.io/syde522-har/</b><br>Code and all project files: <b>https://github.com/aiiitsh/syde522-har</b></p>
<p class="muted">University of Waterloo · Fall 2026</p>
</div>

<h2>1. What the app does</h2>
<p>ActivityLens turns the project into something anyone can try. You open the page on a phone, tap <b>Start</b>, put the phone in your pocket or on your belt, and the page tells you what you are doing: walking, walking upstairs, walking downstairs, sitting, standing or lying down. It reads the phone's accelerometer and gyroscope through the browser, cuts the stream into 2.56 second windows (128 samples at 50 Hz, the same as the UCI HAR dataset), and runs a small 1-D CNN on each window. A new answer appears every 1.28 seconds. Everything runs on the phone: no sensor data is sent anywhere.</p>
{fig(f'<div class="two">{img(f"{S}/01_live_start.png","78%")}{img(f"{S}/04_desktop_live_tab.png")}</div>', "Left: the Live tab on a phone before starting. Right: the same page on a laptop, with the three tabs (Live, Try a sample, Results &amp; About).")}

<h2 class="pb">2. Live recognition of all six activities</h2>
<p>To show the live tab working without a person walking around, we replayed the real sensor recordings of test person 9 (someone the model never saw in training) into the page as if they came from the phone's sensors. The page recognized each activity. The bars show the model's confidence for each class, and the coloured strip at the bottom is a timeline of the last minute.</p>
{fig(f'<div class="grid">{grid}</div>', "The Live tab while replaying each activity of an unseen test person. Sitting and standing are the hardest pair (67% and 62% confidence), which matches the confusion matrix in the paper; lying is recognized with 100% confidence.")}

<h2>3. Sensor check and recording new data</h2>
<p>Two expandable panels help when something looks wrong. <b>Sensor check</b> shows the raw numbers coming from the phone, already converted to the dataset's units and axes (acceleration in g, rotation in rad/s), and the measured sampling rate. <b>Record labelled data</b> lets a user record a few windows of a chosen activity and download them as a CSV file, which can be used to test the model on new people.</p>
{fig(img(f"{S}/03_live_sensor_check.png", "30%"), "The full Live tab with the Sensor check and Record labelled data panels open.")}

<h2 class="pb">4. Try a sample (no phone needed)</h2>
<p>On a laptop there are no motion sensors, so the <b>Try a sample</b> tab replays real windows from the test set. Each button loads a window, draws its signals and shows the prediction next to the true label.</p>
{fig(img(f"{S}/05_sample_walking.png", "78%"), "Try a sample: a walking window from the test set, its signals, and the model's answer.")}
{fig(f'<div class="two">{img(f"{S}/05_sample_sitting.png")}{img(f"{S}/05_sample_lying.png")}</div>', "The same tab for a sitting window (left) and a lying window (right).")}

<h2 class="pb">5. Upload a sensor file</h2>
<p>Users can also upload a CSV file with six columns (<code>ax, ay, az</code> in g and <code>gx, gy, gz</code> in rad/s). The page splits it into windows and labels each one, so recordings from other apps can be checked too.</p>
{fig(img(f"{S}/06_upload.png"), "Uploading a CSV that contains walking followed by standing: the page labels each window and draws the timeline.")}

<h2 class="pb">6. Results &amp; About</h2>
<p>The last tab summarizes the project: the test macro-F1 of all methods on the 9 unseen people, with error bars, and a short model card that says what the app model is, how well it does, and its limits.</p>
{fig(img(f"{S}/07_results.png"), "The Results &amp; About tab.")}

<h2 class="pb">7. How each feature was built and checked</h2>
<table><tr><th>#</th><th>Feature</th><th>How it was built</th><th>How it was checked</th></tr>
<tr><td>1</td><td>Small model for the phone</td><td>A 1-D CNN (2 conv layers, 6,342 weights, 133 KB as JSON) trained in Keras on 6 channels (total acceleration and gyroscope, the two signals every phone gives), with random rotation augmentation so it still works when the phone is held differently.</td><td>Test macro-F1 on the 9 unseen people: <b>{st.mean(f1):.3f} ± {st.stdev(f1):.3f}</b> over 5 training runs; <b>{st.mean(f1r):.3f}</b> when the test data is randomly rotated.</td></tr>
<tr><td>2</td><td>CNN in plain JavaScript</td><td><code>model.js</code> does the conv, pooling and dense layers by hand from the exported weights, so no machine learning library is needed.</td><td>Python and JavaScript outputs compared on test windows: largest difference 0.0000017.</td></tr>
<tr><td>3</td><td>Phone sensors to dataset format</td><td>Browser <code>devicemotion</code> events are mapped to the dataset's axes, converted to g and rad/s, and the stream is resampled to exactly 50 Hz.</td><td>Sensor check panel; replayed test data gives the correct labels.</td></tr>
<tr><td>4</td><td>Stable answers</td><td>Windows of 128 samples with 50% overlap; the last 3 predictions are averaged; below 60% confidence the page says "Not sure".</td><td>End-to-end replay of all six activities (Figure B2).</td></tr>
<tr><td>5</td><td>Try a sample / Upload</td><td>Real test windows stored in <code>samples.json</code>; CSV parser with the same windowing as the live tab.</td><td>Figures B4&ndash;B6.</td></tr>
<tr><td>6</td><td>Results tab</td><td>Reads <code>summary.json</code> written by notebook 05, so the site always shows the same numbers as the paper.</td><td>Figure B7.</td></tr>
<tr><td>7</td><td>Hosting</td><td>Static site in <code>docs/</code>, served by GitHub Pages over HTTPS (phones only allow motion sensors on secure pages).</td><td>Opened from the public URL.</td></tr>
</table>
<p><b>Limits.</b> The training data comes from 30 young adults with the phone on the waist, so other placements or people with different walking patterns may get lower accuracy. Sitting and standing are often confused because the phone barely moves in either. iPhones ask for permission before sharing motion data, which the Start button handles.</p>
{gh}
<p style="margin-top:24px;color:#64748b;font-size:9pt">Ahmed Hesham Desoky · ahdesoky@uwaterloo.ca · SYDE 522 Final Project bonus. AI assistance (Claude, Anthropic) was used for coding and writing, as stated in the paper.</p>
</body></html>"""
open("/tmp/har/bonus/bonus.html", "w").write(html)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(); await pg.goto("file:///tmp/har/bonus/bonus.html"); await pg.wait_for_timeout(500)
        await pg.pdf(path=OUT, format="Letter", print_background=True, margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        await b.close()
asyncio.run(main()); print(OUT)
