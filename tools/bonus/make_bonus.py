"""Bonus PDF (v2): ActivityLens app report with screenshots of every feature."""
import base64, asyncio, sys, pandas as pd, statistics as st
from playwright.async_api import async_playwright
B = "/tmp/har/bonus"; S = "/tmp/har/video/shots"
RES = sys.argv[1] if len(sys.argv) > 1 else "/tmp/har/repo/results"
OUT = f"{B}/SYDE522_Bonus_ActivityLens_App_Ahmed_Hesham_Desoky.pdf"
def src(p): return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
APP = pd.read_csv(f"{RES}/app_model_test.csv"); f1, f1r = APP.test_f1, APP.test_f1_rotated
n = [0]
def fig(body, cap):
    n[0] += 1; return f'<figure>{body}<figcaption><b>Figure {n[0]}.</b> {cap}</figcaption></figure>'
def img(p, w="100%", cls="shot"): return f'<img class="{cls}" style="width:{w}" src="{src(p)}">'
acts = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
grid = "".join(f'<div class="cell">{img(f"{S}/02_live_{a}.png", "100%", "phone")}<div class="lab">{a.capitalize()}</div></div>' for a in acts)
FONT = "/usr/share/fonts/opentype/inter/"
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: Inter; src: url(file://{FONT}Inter-Regular.otf); font-weight: 400; }}
@font-face {{ font-family: Inter; src: url(file://{FONT}Inter-Medium.otf); font-weight: 500; }}
@font-face {{ font-family: Inter; src: url(file://{FONT}Inter-SemiBold.otf); font-weight: 600; }}
@font-face {{ font-family: Inter; src: url(file://{FONT}Inter-Bold.otf); font-weight: 700; }}
@page {{ size: Letter; margin: 16mm 16mm 18mm; }}
* {{ box-sizing: border-box }}
body {{ font-family: Inter, sans-serif; font-size: 10pt; color: #1e293b; line-height: 1.5; margin: 0 }}
h2 {{ font-size: 15pt; font-weight: 700; color: #0f172a; margin: 0 0 6px; break-after: avoid }}
h2 .num {{ color: #0284c7; margin-right: 8px }}
p {{ margin: 0 0 8px }}
.section {{ break-inside: avoid; margin-bottom: 18px }}
.pb {{ break-before: page }}
.cover {{ height: 245mm; display: flex; flex-direction: column; justify-content: space-between; break-after: page;
          background: linear-gradient(160deg, #0b1220 0%, #13213d 70%, #0e3a5c 100%); color: #f1f5f9; border-radius: 14px; padding: 22mm 18mm }}
.cover .kicker {{ color: #38bdf8; font-weight: 600; letter-spacing: .12em; font-size: 9.5pt }}
.cover h1 {{ font-size: 40pt; margin: 8px 0 6px; font-weight: 700; letter-spacing: -.01em }}
.cover .sub {{ font-size: 14pt; color: #cbd5e1; max-width: 120mm }}
.cover .hero {{ display: flex; gap: 10mm; align-items: flex-end; justify-content: center }}
.cover .hero img {{ border-radius: 10px; box-shadow: 0 10px 30px rgba(0,0,0,.45) }}
.cover .who {{ font-size: 12pt }} .cover .who b {{ font-size: 15pt }} .cover .links {{ color: #94a3b8; font-size: 9.5pt; margin-top: 6px }}
.cover .links span {{ color: #38bdf8 }}
figure {{ margin: 8px 0 4px; break-inside: avoid }}
figcaption {{ font-size: 8.5pt; color: #475569; margin-top: 5px }}
.shot {{ border: 1px solid #e2e8f0; border-radius: 8px; display: block; margin: 0 auto }}
.phone {{ border: 5px solid #1e293b; border-radius: 14px; display: block }}
.grid6 {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 7px }} .cell .lab {{ text-align: center; font-size: 8.5pt; font-weight: 600; margin-top: 3px }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start }}
.side {{ display: grid; grid-template-columns: 0.9fr 1.1fr; gap: 16px; align-items: start }}
.flow {{ display: flex; gap: 6px; align-items: stretch; margin: 10px 0 6px }}
.flow div {{ flex: 1; background: #f1f5f9; border-radius: 8px; padding: 7px 8px; font-size: 8.3pt; text-align: center }}
.flow div b {{ display: block; color: #0369a1; font-size: 8.8pt }}
.flow .ar {{ flex: 0 0 auto; background: none; padding: 0; align-self: center; color: #94a3b8; font-size: 13pt }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 }}
.kpi {{ background: #f0f9ff; border-radius: 10px; padding: 9px 10px }} .kpi b {{ display: block; font-size: 16pt; color: #0369a1 }} .kpi span {{ font-size: 8.3pt; color: #475569 }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.8pt }} th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 6px; vertical-align: top; text-align: left }}
th {{ background: #f8fafc; font-weight: 600 }}
code {{ font-size: 8.5pt; background: #f1f5f9; padding: 0 3px; border-radius: 3px }}
.note {{ font-size: 8.5pt; color: #64748b }}
</style></head><body>
<div class="cover">
 <div><div class="kicker">SYDE 522 FINAL PROJECT · BONUS</div>
 <h1>ActivityLens</h1>
 <div class="sub">A live, private, in-browser activity recognizer built from the project's best phone-sized model</div></div>
 <div class="hero">{img(f"{S}/02_live_walking.png", "44mm", "")}{img(f"{S}/02_live_upstairs.png", "44mm", "")}{img(f"{S}/02_live_lying.png", "44mm", "")}</div>
 <div><div class="who"><b>Ahmed Hesham Desoky</b><br>ahdesoky@uwaterloo.ca · University of Waterloo · Fall 2026</div>
 <div class="links">Live app <span>aiiitsh.github.io/syde522-har</span> &nbsp;·&nbsp; Code <span>github.com/aiiitsh/syde522-har</span></div></div>
</div>

<div class="section"><h2><span class="num">1</span>What the app does</h2>
<p>ActivityLens turns the project into something anyone can try. Open the page on a phone, tap <b>Start</b>, and put the phone in a front pocket or on a belt. The page then names what you are doing (walking, walking upstairs, walking downstairs, sitting, standing or lying down) and updates every 1.28 seconds. It works for people the model never saw, because the model was chosen and tested on held-out people. Everything runs on the phone, and no sensor data leaves it.</p>
<div class="flow"><div><b>Phone sensors</b>accelerometer and gyroscope events</div><div class="ar">→</div><div><b>Convert</b>to the dataset's axes and units (g, rad/s)</div><div class="ar">→</div><div><b>Resample</b>to exactly 50 Hz</div><div class="ar">→</div><div><b>Window</b>last 128 samples (2.56 s), every 64</div><div class="ar">→</div><div><b>1-D CNN</b>6,342 weights, in plain JavaScript</div><div class="ar">→</div><div><b>Smooth</b>average of the last 3 answers; "Not sure" below 60%</div></div>
<div class="kpis"><div class="kpi"><b>{f1.mean():.3f}</b><span>test macro-F1 on 9 unseen people (mean of 5 runs, sd {f1.std():.3f})</span></div>
<div class="kpi"><b>{f1r.mean():.3f}</b><span>macro-F1 when the test phones are randomly rotated</span></div>
<div class="kpi"><b>133 KB</b><span>model download; no server, no tracking</span></div>
<div class="kpi"><b>1.7e-6</b><span>largest difference between the JavaScript and Keras outputs</span></div></div></div>

<div class="section"><h2><span class="num">2</span>Live recognition of all six activities</h2>
<p>To show the Live tab working without someone walking around, the real sensor recordings of test person 9 (never used in training) were replayed into the page as phone motion events. The bars show the model's confidence for each class, and the coloured strip is a timeline of the last minute.</p>
{fig(f'<div class="grid6">{grid}</div>', "The Live tab at the end of each activity of an unseen test person. Walking, upstairs, downstairs and lying are recognized with 99 to 100% confidence and sitting with 72%. During standing most windows were labelled standing (orange in the timeline), but the last one fell below the 60% threshold (57% standing, 43% sitting), so the page shows Not sure. Sitting versus standing is the hardest pair, as in the paper.")}</div>

<div class="section pb"><h2><span class="num">3</span>Sensor check and recording new data</h2>
<div class="side"><div>{img(f"{B}/c_sensor.png", "100%")}<figcaption><b>Figure {n[0]+1}.</b> The Sensor check and Record labelled data panels on the Live tab.</figcaption></div>
<div><p><b>Sensor check</b> shows the numbers coming from the phone after they are converted to the dataset's units and axes, and the measured sampling rate. Standing upright, the first acceleration value should read about +1.0 g; if a phone reports the opposite sign, one tick box flips it.</p>
<p><b>Record labelled data</b> records 60 seconds of a chosen activity and saves it as a CSV file on the phone. These files can be uploaded on the next tab to test the model on new people, or kept to extend the dataset.</p></div></div></div>
{"" if (n.__setitem__(0, n[0] + 1) or True) else ""}

<div class="section"><h2><span class="num">4</span>Try a sample, no phone needed</h2>
<p>A laptop has no motion sensors, so the <b>Try a sample</b> tab replays six real windows from the test people, one per activity. Each button draws the window's acceleration and rotation signals and shows the model's answer next to the true label.</p>
{fig(f'<div class="two">{img(f"{B}/c_05_sample_walking.png")}{img(f"{B}/c_05_sample_sitting.png")}</div>', "Try a sample: a walking window (left) and a sitting window (right) from unseen test people, with their signals and the model's answer.")}</div>

<div class="section pb"><h2><span class="num">5</span>Upload a sensor file</h2>
<div class="side"><div>{img(f"{B}/c_06_upload.png")}<figcaption><b>Figure {n[0]+1}.</b> Uploading a CSV with walking followed by standing: 15 windows labelled.</figcaption></div>
<div><p>Users can upload a CSV file with six columns: <code>ax, ay, az</code> in g and <code>gx, gy, gz</code> in rad/s, sampled at 50 Hz. Files saved by <b>Record</b> on the Live tab have exactly this format. The page cuts the file into windows with the same code as the Live tab, labels each window and counts the results.</p>
<p>The test file here was built from a real test person's walking (8 windows) and standing (7 windows) recordings. The page labelled all 8 walking windows correctly and 5 of the 7 standing windows, calling the other 2 sitting.</p></div></div></div>
{"" if (n.__setitem__(0, n[0] + 1) or True) else ""}

<div class="section"><h2><span class="num">6</span>Results &amp; About</h2>
<div class="side"><div>{img(f"{B}/c_07_results.png")}<figcaption><b>Figure {n[0]+1}.</b> The Results &amp; About tab: every method's test score with error bars, and the model card.</figcaption></div>
<div><p>The last tab explains the project to a visitor. A chart shows the test macro-F1 of all 16 methods on the 9 unseen people, with 95% confidence intervals, coloured by whether the method reads the engineered features or the raw signals. The numbers are read from <code>summary.json</code>, which the final notebook writes, so the site always matches the paper.</p>
<p>A short <b>model card</b> states the task, the model, the training data and its licence, the test results, the known weaknesses (sitting versus standing; other body positions) and the privacy guarantee. At page load the app also re-runs the JavaScript model on 20 test windows and checks the answers against Keras.</p></div></div></div>
{"" if (n.__setitem__(0, n[0] + 1) or True) else ""}

<div class="section pb"><h2><span class="num">7</span>How each feature was built and checked</h2>
<table><tr><th style="width:17%">Feature</th><th style="width:47%">How it was built</th><th>How it was checked</th></tr>
<tr><td><b>Phone-sized model</b></td><td>1-D CNN with 2 convolutional layers of 32 filters (6,342 weights) trained in Keras on the 6 signals a browser gives (total acceleration and gyroscope), with random-rotation augmentation. Early stopping used 3 training people; the 9 test people were only used for the final score.</td><td>Test macro-F1 {f1.mean():.3f} ± {f1.std():.3f} over 5 training runs; {f1r.mean():.3f} with randomly rotated test data.</td></tr>
<tr><td><b>CNN in plain JavaScript</b></td><td><code>model.js</code> implements convolution with same padding, ReLU, max pooling, global average pooling and the dense softmax layer from the exported weights. No machine-learning library is loaded.</td><td>Matches Keras on 20 test windows to within 1.7 × 10⁻⁶; the check runs again on every page load.</td></tr>
<tr><td><b>Sensor pipeline</b></td><td>Browser <code>devicemotion</code> events are rotated into the dataset's axes, converted from m/s² to g and from deg/s to rad/s, and linearly interpolated onto a 20 ms grid.</td><td>Sensor check panel; the measured rate and the gravity reading match the dataset.</td></tr>
<tr><td><b>Stable answers</b></td><td>128-sample windows with 50% overlap; the last 3 predictions are averaged, and below 60% confidence the page shows "Not sure".</td><td>Replay of all six activities of an unseen person (Figure 1); low-confidence windows show Not sure instead of a wrong label.</td></tr>
<tr><td><b>Samples and upload</b></td><td>Six real test windows stored in <code>samples.json</code>; a CSV parser that reuses the Live tab's windowing.</td><td>Figures 3 and 4.</td></tr>
<tr><td><b>Results tab</b></td><td>Chart drawn from <code>summary.json</code> written by notebook 05; model card written from the same results.</td><td>Figure 5.</td></tr>
<tr><td><b>Hosting</b></td><td>Static files in <code>docs/</code>, served over HTTPS by GitHub Pages; phones only share motion sensors with secure pages, and iPhones ask for permission when Start is tapped.</td><td>Loaded from the public address on a phone and a laptop.</td></tr>
</table></div>

<div class="section"><h2><span class="num">8</span>Limits</h2>
<p>The training data come from 30 adults aged 19 to 48 with the phone on the waist, so accuracy will be lower for other body positions, for a phone in a bag or hand, and for people who move very differently. Sitting and standing are often confused because the phone barely moves in either. Rotation augmentation makes the model much less sensitive to how the phone sits in a pocket, but not immune.</p></div>

<div class="section"><h2><span class="num">9</span>Where to find it</h2>
<p>The app is served at <b>https://aiiitsh.github.io/syde522-har/</b>. The full project (code, notebooks, every result file, figures, paper, video and this report) is in the public repository <b>https://github.com/aiiitsh/syde522-har</b>; the app's source is in its <code>docs/</code> folder.</p>
<p class="note">AI assistance (Claude, Anthropic) was used for coding and writing, as stated in the paper.</p></div>
</body></html>"""
open(f"{B}/bonus2.html", "w").write(html)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--allow-file-access-from-files"])
        pg = await b.new_page(); await pg.goto(f"file://{B}/bonus2.html"); await pg.wait_for_timeout(800)
        foot = '<div style="font-family:Inter,sans-serif;font-size:7.5pt;color:#94a3b8;width:100%;padding:0 16mm;display:flex;justify-content:space-between"><span>ActivityLens · SYDE 522 Final Project bonus</span><span>Ahmed Hesham Desoky · <span class="pageNumber"></span>/<span class="totalPages"></span></span></div>'
        await pg.pdf(path=OUT, format="Letter", print_background=True, display_header_footer=True, header_template="<span></span>", footer_template=foot,
                     margin={"top": "16mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        await b.close()
asyncio.run(main()); print(OUT)
