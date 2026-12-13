"""Build the 1-2 minute project video: slides + app frames, burned-in subtitles, .srt, music."""
import os, glob, subprocess, textwrap
from PIL import Image, ImageDraw, ImageFont, ImageFilter

V = "/tmp/har/video"; B = f"{V}/build"; os.makedirs(B, exist_ok=True)
for f in glob.glob(f"{B}/*.png"): os.remove(f)
W, H = 1280, 720
BG = (15, 23, 42); FG = (241, 245, 249); MUTED = (148, 163, 184); ACC = (56, 189, 248); ACC2 = (52, 211, 153)
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def font(s, b=False): return ImageFont.truetype(FB if b else F, s)

def base():
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 6], fill=ACC)
    d.text((W - 24, 22), "SYDE 522 Final Project", font=font(16), fill=MUTED, anchor="ra")
    return im

def title(im, t, sub=None):
    d = ImageDraw.Draw(im); d.text((60, 40), t, font=font(40, True), fill=FG)
    if sub: d.text((60, 94), sub, font=font(22), fill=ACC)

def bullets(im, items, x=70, y=160, size=28, width=48, gap=18):
    d = ImageDraw.Draw(im)
    for it in items:
        lines = textwrap.wrap(it, width)
        d.ellipse([x, y + size // 2 - 6, x + 12, y + size // 2 + 6], fill=ACC2)
        for i, ln in enumerate(lines):
            d.text((x + 30, y), ln, font=font(size), fill=FG); y += size + 8
        y += gap
    return y

def paste_fit(im, path, box, bg=(255, 255, 255), pad=10, round_=True):
    x0, y0, x1, y1 = box; src = Image.open(path).convert("RGB")
    bw, bh = x1 - x0 - 2 * pad, y1 - y0 - 2 * pad
    s = min(bw / src.width, bh / src.height); src = src.resize((int(src.width * s), int(src.height * s)), Image.LANCZOS)
    cx, cy = x0 + (x1 - x0 - src.width) // 2, y0 + (y1 - y0 - src.height) // 2
    d = ImageDraw.Draw(im)
    if bg: d.rounded_rectangle([cx - pad, cy - pad, cx + src.width + pad, cy + src.height + pad], 12, fill=bg)
    im.paste(src, (cx, cy))

def subtitle(im, text):
    if not text: return im
    im = im.copy(); d = ImageDraw.Draw(im, "RGBA")
    lines = textwrap.wrap(text, 70); fs = font(26)
    h = len(lines) * 36 + 20; y = H - h - 18
    wmax = max(d.textlength(l, font=fs) for l in lines)
    d.rounded_rectangle([W / 2 - wmax / 2 - 18, y, W / 2 + wmax / 2 + 18, y + h], 10, fill=(0, 0, 0, 190))
    for i, l in enumerate(lines): d.text((W / 2, y + 10 + i * 36), l, font=fs, fill=(255, 255, 255), anchor="ma")
    return im

S = f"{V}/shots"; FG_ = f"{V}/figs"
clips = []   # (image, duration, subtitle)
def add(im, dur, sub): clips.append((im, dur, sub))

# 1 title
im = base(); d = ImageDraw.Draw(im)
d.text((W / 2, 250), "What am I doing right now?", font=font(56, True), fill=FG, anchor="mm")
d.text((W / 2, 320), "Recognizing human activity from smartphone motion sensors", font=font(28), fill=ACC, anchor="mm")
d.text((W / 2, 380), "17 methods compared on people the models never saw, plus a live phone app", font=font(22), fill=MUTED, anchor="mm")
add(im, 6, "Can a phone in your pocket tell whether you are walking, climbing stairs, sitting, standing or lying down?")

# 2 problem
im = base(); title(im, "The problem", "Six everyday activities, one phone on the waist")
bullets(im, ["Phones measure acceleration and rotation 50 times per second",
             "Goal: turn 2.56 seconds of motion into one of 6 activities",
             "Used in fitness tracking, elderly-care fall monitoring and health research",
             "The hard part: the model must work for a NEW person it has never seen"], width=60)
add(im, 9, "The phone's accelerometer and gyroscope give a stream of motion. We want to label every 2.56 second window with the right activity, for people the model has never met.")

# 3 data
im = base(); title(im, "The data: UCI Human Activity Recognition", "30 volunteers, 10,299 windows, 561 hand-made features + raw 9-channel signals")
paste_fit(im, f"{FG_}/fig_raw_examples.png", (60, 140, 1220, 600))
add(im, 9, "We used the UCI HAR dataset: 30 people. 21 people are for training and 9 different people are kept hidden for the final test.")

# 4 methods
im = base(); title(im, "The models", "17 methods, from simple baselines to deep networks")
d = ImageDraw.Draw(im)
cols = [("Baselines", ["Majority class", "Nearest centroid"]),
        ("On 561 features", ["Perceptron", "Ridge regression", "Linear & RBF SVM", "k-NN", "Decision tree", "Random forest", "Gradient boosting", "MLP", "PCA / LDA + classifier"]),
        ("On raw signals", ["1-D CNN", "Simple RNN", "LSTM", "Echo-state reservoir", "MiniRocket (extra)"])]
for i, (h, items) in enumerate(cols):
    x = 70 + i * 390; d.rounded_rectangle([x, 150, x + 360, 590], 14, fill=(30, 41, 59))
    d.text((x + 20, 168), h, font=font(26, True), fill=ACC)
    for j, t in enumerate(items): d.text((x + 24, 220 + j * 38), "• " + t, font=font(22), fill=FG)
add(im, 9, "We compared 17 methods from the course: linear models, SVMs, trees, k-NN and neural networks on the features, plus CNN, RNN, LSTM and reservoir models on the raw signals.")

# 5 testing
im = base(); title(im, "How we tested", "Fair, person-wise evaluation")
y = bullets(im, ["7-fold cross-validation grouped by person (3 people per fold)",
                 "3+ settings varied per method, 5+ trials each, 95% error bars",
                 "Best setting picked on validation only, then ONE final test on 9 unseen people"], x=60, y=150, size=22, width=46, gap=10)
paste_fit(im, f"{FG_}/fig2_sweeps.png", (640, 130, 1240, 600))
add(im, 10, "Every model was tuned with cross-validation split by person, over at least three settings with five or more trials. Only the best setting was tested, once, on the nine hidden people.")

# 6 results
im = base(); title(im, "Results on 9 unseen people", "Macro F1 with 95% bootstrap confidence intervals")
paste_fit(im, f"{FG_}/fig1_comparison.png", (60, 130, 860, 610))
d = ImageDraw.Draw(im)
for j, (k, v) in enumerate([("MiniRocket", "0.974"), ("LDA + MLP", "0.964"), ("Linear SVM", "0.963"), ("Ridge", "0.962"), ("1-D CNN", "0.908"), ("Majority", "0.051")]):
    d.text((900, 170 + j * 52), k, font=font(26), fill=FG); d.text((1210, 170 + j * 52), v, font=font(26, True), fill=ACC2 if j < 4 else MUTED, anchor="ra")
add(im, 10, "MiniRocket scored best with a macro F1 of 0.974, but simple linear models on good features were almost as good, at about 0.96.")

# 7 robustness
im = base(); title(im, "What else we learned", "Confusions, data size and phone orientation")
paste_fit(im, f"{FG_}/fig4_confusion.png", (40, 130, 640, 600))
paste_fit(im, f"{FG_}/fig7_augmentation.png", (650, 130, 1250, 600))
add(im, 10, "Most mistakes are sitting versus standing. A phone held a different way breaks the CNN, 0.97 drops to 0.58, so we trained it with random rotations, which brought it back to 0.87.")

# 8 website: animated live frames
live = sorted(glob.glob(f"{S}/live_*.png"))
for i, p in enumerate(live):
    im = base(); title(im, "ActivityLens: the live web app", "Runs fully in your phone's browser, nothing is uploaded")
    paste_fit(im, p, (60, 135, 460, 595), bg=(30, 41, 59), pad=8)
    bullets(im, ["Reads the phone's motion sensors at 50 Hz", "Small CNN (6,342 weights, 133 KB) in pure JavaScript",
                 "New prediction every 1.28 s with a confidence bar", "Same answers as the Python model (max diff 0.0000017)"],
            x=520, y=190, size=26, width=36)
    sub = ("This is ActivityLens, our web app. It reads the phone's motion sensors and runs the CNN right in the browser."
           if i < len(live) / 2 else "Here it replays a real test person: walking, stairs, sitting, standing and lying are recognized live.")
    add(im, 0.25, sub)

for shot, t, s, sub in [("05_sample_walking.png", "Try a sample", "No phone? Replay real recordings from test people",
                         "On a laptop you can replay real recordings from the test people, or upload your own sensor file."),
                        ("07_results_crop.png", "Results & About", "The project's numbers and a model card, built into the site",
                         "The site also shows the project results and a model card. Everything is public on GitHub.")]:
    im = base(); title(im, t, s); paste_fit(im, f"{S}/{shot}", (60, 130, 1220, 595), bg=(30, 41, 59), pad=8)
    add(im, 6, sub)

# 9 takeaways
im = base(); title(im, "Takeaways")
bullets(im, ["Good features + a linear model is a strong, cheap choice (0.96)",
             "MiniRocket on raw signals was best (0.974); deep nets overfit to training people",
             "Always test on new people, not new windows from the same people",
             "Orientation matters for a real phone app: rotate the training data"], width=58)
add(im, 8, "Takeaways: test on new people, strong features go a long way, and real-world apps need training that matches how phones are really held.")

# 10 end card
im = base(); d = ImageDraw.Draw(im)
d.text((W / 2, 250), "Ahmed Hesham Desoky", font=font(54, True), fill=FG, anchor="mm")
d.text((W / 2, 320), "ahdesoky@uwaterloo.ca", font=font(32), fill=ACC, anchor="mm")
d.text((W / 2, 400), "SYDE 522 Final Project · University of Waterloo · Fall 2026", font=font(22), fill=MUTED, anchor="mm")
d.text((W / 2, 450), "App: aiiitsh.github.io/syde522-har    Code: github.com/aiiitsh/syde522-har", font=font(20), fill=MUTED, anchor="mm")
add(im, 7, "Ahmed Hesham Desoky, ahdesoky@uwaterloo.ca. Thank you for watching.")

# write frames, concat list, srt
lst = open(f"{B}/list.txt", "w"); srt = []; t = 0.0; cur = None
def ts(x): h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60; return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"
for i, (im, dur, sub) in enumerate(clips):
    p = f"{B}/f{i:04d}.png"; subtitle(im, sub).save(p)
    lst.write(f"file '{p}'\nduration {dur}\n")
    if cur and cur[2] == sub: cur[1] = t + dur
    else:
        if cur: srt.append(cur)
        cur = [t, t + dur, sub]
    t += dur
srt.append(cur); lst.write(f"file '{p}'\n"); lst.close()
with open(f"{B}/video.srt", "w") as f:
    for i, (a, b, s) in enumerate(srt, 1): f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{s}\n\n")
total = t; print("total seconds", total)
out = f"{B}/SYDE522_Final_Project_Video_Ahmed_Hesham_Desoky.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{B}/list.txt", "-i", f"{V}/music.wav",
                "-filter_complex", f"[0:v]fps=30,format=yuv420p,fade=t=in:st=0:d=1,fade=t=out:st={total-1.5}:d=1.5[v];[1:a]atrim=0:{total},afade=t=in:st=0:d=2,afade=t=out:st={total-4}:d=4,volume=0.8[a]",
                "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-c:a", "aac", "-b:a", "160k",
                "-movflags", "+faststart", "-t", str(total), out], check=True)
print(out)
