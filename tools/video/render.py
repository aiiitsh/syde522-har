"""Render the project video (1920x1080, 30 fps): animated scenes, subtitles, music."""
import json, glob, subprocess, sys, math, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter
RES = sys.argv[1] if len(sys.argv) > 1 else "/tmp/har/repo/results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/har/video2/SYDE522_Final_Project_Video_Ahmed_Hesham_Desoky.mp4"
PREVIEW = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
W, H, FPS = 1920, 1080, 30
FD = "/usr/share/fonts/opentype/inter/"
_fc = {}
def F(size, w="Regular", disp=False):
    k = (size, w, disp)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}{'InterDisplay' if disp else 'Inter'}-{w}.otf", size)
    return _fc[k]
BG0, BG1 = np.array([8, 14, 28]), np.array([17, 28, 52])
TXT, MUT, ACC, GRN, ORG = (241, 245, 249), (148, 163, 184), (56, 189, 248), (52, 211, 153), (251, 146, 60)
CARD = (22, 34, 60)
ACT = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
ACOL = [(59, 130, 246), (16, 185, 129), (234, 179, 8), (139, 92, 246), (249, 115, 22), (239, 68, 68)]
yy, xx = np.mgrid[0:H, 0:W]
r = np.sqrt(((xx - W * 0.3) / W) ** 2 + ((yy - H * 0.2) / H) ** 2)
g = np.clip(1 - r / 1.1, 0, 1)[..., None]
BG = Image.fromarray((BG0 + (BG1 - BG0) * g).astype(np.uint8))
del yy, xx, r, g

def ease(x): x = min(max(x, 0), 1); return 1 - (1 - x) ** 3
def ramp(t, start, d=0.6): return ease((t - start) / d)
def rgba(c, a): return (*c[:3], int(255 * max(0, min(1, a))))
def text(d, xy, s, font, col=TXT, a=1, anchor="la"): d.text(xy, s, font=font, fill=rgba(col, a), anchor=anchor)
def rise(t, start, dist=30): return (1 - ramp(t, start)) * dist

def paste(im, src, xy, a=1, scale=1.0):
    if a <= 0: return
    if scale != 1.0: src = src.resize((max(1, int(src.width * scale)), max(1, int(src.height * scale))), Image.LANCZOS)
    s = src.convert("RGBA")
    if a < 1:
        al = s.getchannel("A").point(lambda v: int(v * a)); s.putalpha(al)
    im.paste(s, (int(xy[0]), int(xy[1])), s)

def rounded(size, radius, fill, shadow=False):
    w, h = size; pad = 30 if shadow else 0
    im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if shadow:
        d.rounded_rectangle([pad, pad + 10, pad + w, pad + h + 10], radius, fill=(0, 0, 0, 120))
        im = im.filter(ImageFilter.GaussianBlur(14)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([pad, pad, pad + w, pad + h], radius, fill=fill)
    return im, pad

def header(d, t, kicker, title):
    text(d, (140, 110 - rise(t, 0.1, 20)), kicker.upper(), F(26, "SemiBold"), ACC, ramp(t, 0.1))
    text(d, (140, 150 - rise(t, 0.25, 20)), title, F(64, "Bold", True), TXT, ramp(t, 0.25))

# ---------------------------------------------------------------- data
S = pd.read_csv(f"{RES}/summary.csv")
A = pd.read_csv(f"{RES}/augmentation.csv").groupby(["aug", "test"]).macro_f1.mean()
APP = pd.read_csv(f"{RES}/app_model_test.csv")
stream = json.load(open("/tmp/har/video/stream.json"))
SHOTS = "/tmp/har/video/shots"
live = [Image.open(p).convert("RGB") for p in sorted(glob.glob(f"{SHOTS}/live_*.png"))]
DISP = {"PCA/LDA + classifier": "LDA + MLP", "Echo-state reservoir": "Reservoir", "Ridge regression": "Ridge", "Gradient boosting": "Gradient boosting"}
FAM = {"Feature-based": ACC, "Raw signal": ORG, "Baseline": MUT}

# ---------------------------------------------------------------- scenes
def s_intro(im, d, t, D):
    sig = np.array(stream["Walking"])[:, 1]; sig = (sig - sig.mean()) / sig.std()
    n = len(sig); k = int(n * min(1, t / 5))
    pts = [(int(W * i / n), int(H * 0.72 + 70 * sig[i])) for i in range(k)]
    if len(pts) > 1: d.line(pts, fill=rgba(ACC, 0.35), width=4)
    text(d, (W / 2, 380 - rise(t, 0.3)), "What am I doing right now?", F(96, "Bold", True), TXT, ramp(t, 0.3), "mm")
    text(d, (W / 2, 480 - rise(t, 1.0)), "Recognizing human activity from smartphone motion sensors", F(40, "Medium"), ACC, ramp(t, 1.0), "mm")
    text(d, (W / 2, 548 - rise(t, 1.7)), "SYDE 522 Final Project  ·  Ahmed Hesham Desoky", F(30), MUT, ramp(t, 1.7), "mm")

def s_problem(im, d, t, D):
    header(d, t, "The problem", "One phone on the waist. Six activities.")
    cw, ch, gap = 470, 150, 40; x0 = (W - (3 * cw + 2 * gap)) / 2
    for i, (a, c) in enumerate(zip(ACT, ACOL)):
        st = 0.8 + 0.35 * i; al = ramp(t, st)
        x = x0 + (i % 3) * (cw + gap); y = 330 + (i // 3) * (ch + gap) + rise(t, st)
        card, pad = rounded((cw, ch), 24, rgba(CARD, 1), True); paste(im, card, (x - pad, y - pad), al)
        d.rounded_rectangle([x + 28, y + 50, x + 78, y + 100], 12, fill=rgba(c, al))
        text(d, (x + 110, y + ch / 2), a, F(46, "SemiBold"), TXT, al, "lm")
    text(d, (W / 2, 790 - rise(t, 3.4)), "The model sees 2.56 seconds of motion and must name the activity,", F(36), MUT, ramp(t, 3.4), "mm")
    text(d, (W / 2, 840 - rise(t, 3.6)), "for people it has never met.", F(36, "SemiBold"), TXT, ramp(t, 3.6), "mm")

def s_data(im, d, t, D):
    header(d, t, "The data", "UCI Human Activity Recognition dataset")
    stats = [("30", "volunteers"), ("10,299", "windows of 2.56 s"), ("50 Hz", "accelerometer + gyroscope"), ("561", "hand-made features")]
    for i, (big, small) in enumerate(stats):
        st = 0.6 + 0.3 * i; x = 140 + i * 430; y = 290 + rise(t, st)
        text(d, (x, y), big, F(72, "Bold", True), ACC, ramp(t, st)); text(d, (x, y + 90), small, F(28), MUT, ramp(t, st))
    for j, (a, c) in enumerate([("Walking", ACOL[0]), ("Lying", ACOL[5])]):
        st = 2.0 + 0.6 * j; al = ramp(t, st); x0, y0, w, h = 140 + j * 840, 520, 800, 330
        card, pad = rounded((w, h), 24, rgba(CARD, 1), True); paste(im, card, (x0 - pad, y0 - pad), al)
        text(d, (x0 + 30, y0 + 24), a, F(34, "SemiBold"), c, al)
        text(d, (x0 + w - 30, y0 + 30), "acceleration, 3 axes", F(24), MUT, al, "ra")
        sig = np.array(stream[a])[:256, :3]
        prog = min(1, max(0, (t - st) / 3.0)); k = max(2, int(256 * prog))
        for ax_i, col in enumerate([(147, 197, 253), (110, 231, 183), (253, 186, 116)]):
            s = sig[:, ax_i]; s = (s - 0) / 12
            pts = [(x0 + 30 + (w - 60) * i / 255, y0 + 200 - 110 * s[i]) for i in range(k)]
            d.line(pts, fill=rgba(col, al), width=3)
    text(d, (140, 900 - rise(t, 5.5)), "Moving activities oscillate; still ones differ only in which way gravity points.", F(32), MUT, ramp(t, 5.5))

def s_split(im, d, t, D):
    header(d, t, "Fair testing", "New people, not new windows")
    rng = np.random.RandomState(4); test_ids = set(rng.choice(30, 9, replace=False))
    order = [i for i in range(30) if i not in test_ids]
    fold = (int(max(0, t - 5.2) / 1.1)) % 7 if t > 5.2 else -1
    for i in range(30):
        x = 240 + (i % 10) * 150; y = 340 + (i // 10) * 150; st = 0.6 + 0.03 * i
        is_test = i in test_ids; ph = ramp(t, 2.2)
        col = MUT
        if t > 2.2: col = tuple(int(a + (b - a) * ph) for a, b in zip(MUT, ORG if is_test else ACC))
        if not is_test and fold >= 0 and order.index(i) // 3 == fold: col = GRN
        rr = 46; al = ramp(t, st)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=rgba(col, al * (0.35 if (is_test and t > 5.2) else 1)))
        d.ellipse([x - 14, y - 30, x + 14, y - 2], fill=rgba(BG0, al)); d.rounded_rectangle([x - 24, y + 4, x + 24, y + 30], 10, fill=rgba(BG0, al))
    ly = 800
    for k, (c, s, st) in enumerate([(ACC, "21 people for training", 2.4), (ORG, "9 people kept for the final test", 2.8), (GRN, "3 at a time held out for validation", 5.2)]):
        x = [240, 720, 1240][k]; al = ramp(t, st)
        d.ellipse([x, ly, x + 28, ly + 28], fill=rgba(c, al)); text(d, (x + 44, ly + 14), s, F(28, "Medium"), TXT, al, "lm")

def s_models(im, d, t, D):
    header(d, t, "The models", "17 methods, from baselines to deep networks")
    cols = [("Baselines", MUT, ["Majority class", "Nearest centroid"]),
            ("On 561 features", ACC, ["Perceptron", "Ridge regression", "k-nearest neighbours", "Linear SVM", "Kernel SVM", "MLP (backprop)",
                                       "Decision tree", "Random forest", "Gradient boosting", "PCA / LDA + classifier"]),
            ("On raw signals", ORG, ["1-D CNN", "Simple RNN", "LSTM", "Echo-state reservoir", "MiniRocket (extra)"])]
    k = 0
    for ci, (h, c, items) in enumerate(cols):
        x = 140 + ci * 560; st = 0.5 + 0.2 * ci
        card, pad = rounded((520, 640), 28, rgba(CARD, 1), True); paste(im, card, (x - pad, 290 - pad + rise(t, st)), ramp(t, st))
        text(d, (x + 36, 320 + rise(t, st)), h, F(36, "Bold"), c, ramp(t, st))
        for j, it in enumerate(items):
            st2 = 1.0 + 0.16 * k; k += 1; al = ramp(t, st2, 0.4)
            y = 390 + j * 52
            d.ellipse([x + 40, y + 12, x + 54, y + 26], fill=rgba(c, al)); text(d, (x + 72, y + 19), it, F(30), TXT, al, "lm")

def s_tests(im, d, t, D):
    header(d, t, "How we tested", "Every knob turned, every result repeated")
    pts = [("3+", "parameters varied for every method"), ("5–35", "trials for each setting"), ("95%", "confidence intervals on every number"), ("1", "single final test on the 9 hidden people")]
    for i, (big, small) in enumerate(pts):
        st = 0.6 + 0.5 * i; y = 320 + i * 150 + rise(t, st)
        text(d, (140, y), big, F(70, "Bold", True), GRN, ramp(t, st)); text(d, (390, y + 38), small, F(32), TXT, ramp(t, st), "lm")
    fig = Image.open("/tmp/har/video2/sweep_panel.png")
    sc = 1.0 + 0.04 * min(1, t / D)
    card, pad = rounded((fig.width + 40, fig.height + 40), 24, (255, 255, 255, 255), True)
    al = ramp(t, 1.4); x, y = 1250, 330 + rise(t, 1.4)
    paste(im, card, (x - pad - 20, y - pad - 20), al); paste(im, fig, (x, y), al, sc if sc < 1.02 else 1.0)

def s_results(im, d, t, D):
    header(d, t, "Results", "Macro-F1 on 9 people no model had seen")
    R = S[S.method != "Majority class"].reset_index(drop=True)
    x0, x1, y0, rowh = 560, 1720, 255, 39
    lo_v, hi_v = 0.75, 1.0
    X = lambda v: x0 + (x1 - x0) * (v - lo_v) / (hi_v - lo_v)
    for v in [0.8, 0.85, 0.9, 0.95, 1.0]:
        d.line([X(v), y0 - 10, X(v), y0 + rowh * len(R)], fill=rgba(MUT, 0.18 * ramp(t, 0.5)), width=2)
        text(d, (X(v), y0 + rowh * len(R) + 14), f"{v:.2f}", F(24), MUT, ramp(t, 0.5), "ma")
    for i, r in enumerate(R.itertuples()):
        st = 0.8 + 0.12 * i; p = ramp(t, st, 1.0); y = y0 + i * rowh + rowh / 2
        c = FAM[r.family]; top = i < 4
        text(d, (x0 - 24, y), DISP.get(r.method, r.method), F(28, "SemiBold" if top else "Regular"), TXT if top else MUT, ramp(t, st), "rm")
        v = lo_v + (r.test_f1 - lo_v) * p
        d.rounded_rectangle([x0, y - 12, max(x0 + 4, X(v)), y + 12], 8, fill=rgba(c, 0.85 if top else 0.55))
        if p > 0.95:
            a2 = ramp(t, st + 1.0)
            d.line([X(r.lo), y, X(r.hi), y], fill=rgba(TXT, 0.8 * a2), width=3)
            for e in (r.lo, r.hi): d.line([X(e), y - 9, X(e), y + 9], fill=rgba(TXT, 0.8 * a2), width=3)
            text(d, (X(r.hi) + 16, y), f"{r.test_f1:.3f}", F(24, "SemiBold"), TXT if top else MUT, a2, "lm")
    for k, (f, c) in enumerate(FAM.items()):
        x = 900 + k * 300; al = ramp(t, 3.0)
        d.rounded_rectangle([x, 935, x + 26, 961], 6, fill=rgba(c, al)); text(d, (x + 40, 948), {"Feature-based": "engineered features", "Raw signal": "raw signals", "Baseline": "baseline"}[f], F(26), MUT, al, "lm")

def s_insight(im, d, t, D):
    header(d, t, "What else we learned", "Real phones are not held the same way")
    bars = [("Trained normally", A["none", "normal"], A["none", "rotated"]), ("Trained with random rotations", A["rotation", "normal"], A["rotation", "rotated"])]
    x0, base, hmax = 200, 800, 440
    for gi, (lab, nrm, rot) in enumerate(bars):
        gx = x0 + gi * 560
        for bi, (v, c, nm) in enumerate([(nrm, ACC, "phone upright"), (rot, ORG, "phone rotated")]):
            st = 0.8 + gi * 1.2 + bi * 0.4; p = ramp(t, st, 1.0)
            x = gx + bi * 200; hgt = hmax * (v - 0.3) / 0.7 * p
            d.rounded_rectangle([x, base - hgt, x + 160, base], 14, fill=rgba(c, 0.9))
            if p > 0.9: text(d, (x + 80, base - hgt - 16), f"{v:.2f}", F(38, "Bold"), TXT, ramp(t, st + 0.8), "mb")
            text(d, (x + 80, base + 18), nm, F(24), MUT, ramp(t, st), "ma")
        text(d, (gx + 180, base + 70), lab, F(30, "SemiBold"), TXT, ramp(t, 0.8 + gi * 1.2), "ma")
    tx = 1340; al = ramp(t, 3.6)
    for j, s in enumerate(["A CNN collapses when the", "phone is turned in the pocket.", "", "Training on rotated copies", "fixes most of it, so the", "app model uses rotations."]):
        text(d, (tx, 420 + j * 52 + rise(t, 3.6)), s, F(36, "Medium" if j < 2 else "Regular"), TXT if j < 2 else MUT, al)
    text(d, (tx, 800 + rise(t, 5.5)), "Hardest pair for every model:", F(30), MUT, ramp(t, 5.5))
    text(d, (tx, 845 + rise(t, 5.7)), "sitting vs standing", F(40, "Bold"), ACOL[3], ramp(t, 5.7))

def phone_frame(img, w):
    sc = w / img.width; ph = img.resize((w, int(img.height * sc)), Image.LANCZOS)
    fr, pad = rounded((w + 36, ph.height + 36), 48, (30, 41, 59, 255), True)
    out = fr.copy(); mask = Image.new("L", ph.size, 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, ph.width, ph.height], 32, fill=255)
    out.paste(ph, (pad + 18, pad + 18), mask); return out, pad

def s_app(im, d, t, D):
    header(d, t, "ActivityLens", "The model, live in your phone's browser")
    idx = min(len(live) - 1, int(max(0, t - 1.0) / (D - 2.0) * len(live)))
    fr, pad = phone_frame(live[idx], 318)
    paste(im, fr, (255 - pad, 245 - pad + rise(t, 0.5, 60)), ramp(t, 0.5))
    feats = [("Live recognition", "reads the motion sensors at 50 Hz, new answer every 1.28 s"),
             ("Tiny model", "a 6,342-weight CNN running in plain JavaScript"),
             ("Private", "no data ever leaves the phone"),
             ("Checked", f"test macro-F1 {APP.test_f1.mean():.2f}; matches Python to 0.000002"),
             ("No phone? No problem", "replay real recordings or upload a CSV file")]
    for i, (h, s) in enumerate(feats):
        st = 1.2 + 1.6 * i; y = 280 + i * 120 + rise(t, st)
        d.rounded_rectangle([820, y + 6, 832, y + 70], 6, fill=rgba(GRN, ramp(t, st)))
        text(d, (860, y), h, F(38, "SemiBold"), TXT, ramp(t, st)); text(d, (860, y + 50), s, F(28), MUT, ramp(t, st))
    text(d, (820, 905 - rise(t, 9)), "aiiitsh.github.io/syde522-har", F(34, "SemiBold"), ACC, ramp(t, 9))

def s_take(im, d, t, D):
    header(d, t, "Takeaways", "What this project shows")
    pts = ["Always test on new people, not new windows of the same people.",
           "Good features with a linear model are strong and cheap (about 0.96).",
           "Random-kernel MiniRocket was best (0.974); trained networks did worse on new people.",
           "A real app needs training that matches how phones are really carried."]
    for i, s in enumerate(pts):
        st = 0.6 + 1.2 * i; y = 330 + i * 130 + rise(t, st)
        text(d, (140, y), f"0{i + 1}", F(54, "Bold", True), ACC, ramp(t, st)); text(d, (260, y + 30), s, F(38), TXT, ramp(t, st), "lm")

def s_end(im, d, t, D):
    text(d, (W / 2, 420 - rise(t, 0.2)), "Ahmed Hesham Desoky", F(96, "Bold", True), TXT, ramp(t, 0.2), "mm")
    text(d, (W / 2, 520 - rise(t, 0.6)), "ahdesoky@uwaterloo.ca", F(48, "Medium"), ACC, ramp(t, 0.6), "mm")
    text(d, (W / 2, 620 - rise(t, 1.0)), "SYDE 522 Final Project  ·  University of Waterloo  ·  Fall 2026", F(32), MUT, ramp(t, 1.0), "mm")
    text(d, (W / 2, 690 - rise(t, 1.3)), "github.com/aiiitsh/syde522-har", F(30), MUT, ramp(t, 1.3), "mm")

SCENES = [(s_intro, 8), (s_problem, 11), (s_data, 12), (s_split, 11), (s_models, 11), (s_tests, 10),
          (s_results, 14), (s_insight, 11), (s_app, 16), (s_take, 8), (s_end, 6)]
SUBS = [  # (start, end, text) in global seconds
 (1.0, 7.5, "Can the phone in your pocket tell what you are doing?"),
 (8.5, 13.5, "Walking, climbing stairs, sitting, standing or lying down."),
 (13.5, 18.7, "The hard part: it has to work for people it has never seen before."),
 (19.5, 25, "We used the UCI HAR dataset: 30 people wearing a phone on the waist."),
 (25, 30.7, "Each 2.56-second window comes as raw motion signals and as 561 hand-made features."),
 (31.5, 36.5, "21 people are used for training. 9 people are locked away until the very end."),
 (36.5, 41.7, "Every setting is checked on 3 training people the model did not learn from."),
 (42.5, 47.5, "We compared 17 methods from the course and beyond."),
 (47.5, 52.7, "Some read the hand-made features; others learn straight from the raw signals."),
 (53.5, 58, "Each method had at least three parameters varied."),
 (58, 62.7, "Every result was repeated five or more times, with 95% error bars."),
 (63.5, 69.5, "On the 9 unseen people, MiniRocket scored best, with a macro-F1 of %.3f." % S.iloc[0].test_f1),
 (69.5, 76.7, "Simple linear models on good features came very close, and train in seconds."),
 (77.5, 83, "Turning the phone in the pocket confuses a normally trained network."),
 (83, 87.7, "Training it with random rotations brings most of the accuracy back."),
 (88.5, 95, "ActivityLens runs the model live in the phone's browser."),
 (95, 103.7, "Here it follows a real test person through all six activities, using data it never trained on."),
 (104.5, 111.7, "Test on new people, keep models simple, and train for the real world."),
 (112.5, 117.5, "Ahmed Hesham Desoky  ·  ahdesoky@uwaterloo.ca"),
]

def subtitle(im, tg):
    for a, b, s in SUBS:
        if a <= tg < b:
            al = min(1, (tg - a) / 0.25, (b - tg) / 0.25)
            d = ImageDraw.Draw(im, "RGBA"); f = F(38, "Medium")
            w = d.textlength(s, font=f); x = W / 2; y = H - 70
            d.rounded_rectangle([x - w / 2 - 28, y - 34, x + w / 2 + 28, y + 30], 18, fill=(0, 0, 0, int(165 * al)))
            d.text((x, y - 2), s, font=f, fill=(255, 255, 255, int(255 * al)), anchor="mm")

def frame(tg):
    acc = 0
    for fn, D in SCENES:
        if tg < acc + D:
            t = tg - acc; im = BG.copy(); d = ImageDraw.Draw(im, "RGBA"); fn(im, d, t, D)
            a = min(1, t / 0.45, (D - t) / 0.45)
            if a < 1: im = Image.blend(BG, im, max(0, a))
            subtitle(im, tg); return im
        acc += D
    return BG.copy()

TOTAL = sum(D for _, D in SCENES)
if __name__ == "__main__":
    # small sweep figure for the tests scene
    fig = Image.open("/tmp/har/video2/sweep_src.png"); fig.thumbnail((560, 520), Image.LANCZOS); fig.save("/tmp/har/video2/sweep_panel.png")
    if PREVIEW:
        for tg in PREVIEW: frame(tg).save(f"/tmp/har/video2/prev_{tg:06.2f}.png")
        sys.exit()
    with open("/tmp/har/video2/subs.srt", "w") as f:
        ts = lambda x: f"{int(x//3600):02d}:{int(x%3600//60):02d}:{int(x%60):02d},{int(round((x-int(x))*1000)):03d}"
        for i, (a, b, s) in enumerate(SUBS, 1): f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{s}\n\n")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-i", "/tmp/har/video2/music2.wav", "-filter_complex", f"[1:a]atrim=0:{TOTAL},afade=t=out:st={TOTAL-4}:d=4,volume=0.9[a]",
                          "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", OUT], stdin=subprocess.PIPE)
    n = int(TOTAL * FPS)
    for i in range(n):
        p.stdin.write(frame(i / FPS).tobytes())
        if i % 300 == 0: print(i, n, flush=True)
    p.stdin.close(); p.wait(); print("done", OUT, TOTAL)
