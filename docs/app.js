// ActivityLens: reads the phone's motion sensors, resamples to 50 Hz, and runs the CNN.
const CLASSES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"];
const COLORS = ["#2b6cb0", "#38a169", "#d69e2e", "#805ad5", "#dd6b20", "#e53e3e"];
const G = 9.80665, DEG = Math.PI / 180, FS = 50, DT = 1000 / FS, WIN = 128, HOP = 64, MIN_CONF = 0.6;
const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === b.dataset.tab));
});
$("legend").innerHTML = CLASSES.map((c, i) => `<span style="--c:${COLORS[i]}">${c}</span>`).join("");
$("recLabel").innerHTML = CLASSES.map(c => `<option>${c}</option>`).join("");

function renderBars(el, p) {
  el.innerHTML = CLASSES.map((c, i) => `<div class="bar"><span class="name">${c}</span>
    <span class="track"><span class="fill" style="display:block;width:${(100 * p[i]).toFixed(1)}%;background:${COLORS[i]}"></span></span>
    <span class="pct">${(100 * p[i]).toFixed(0)}%</span></div>`).join("");
}

// ---------------------------------------------------------------- live sensors
// Phone axes -> dataset axes. In the dataset, x points up along the body when standing
// (about +1 g). On a phone held upright in portrait, that is the phone's y axis.
// The mapping is a 90-degree rotation about z, applied to both sensors.
function toDataset(ax, ay, az, gx, gy, gz) { return [ay, -ax, az, gy, -gx, gz]; }

let buf = [], last = null, nextT = null, sinceHop = 0, probsHist = [], timeline = [], evCount = 0, evT0 = 0;
let recording = null, running = false;

function onMotion(e) {
  const a = e.accelerationIncludingGravity, r = e.rotationRate;
  if (!a || a.x === null) return;
  const s = $("flip").checked ? -1 : 1;
  const t = performance.now();
  const v = toDataset(s * a.x / G, s * a.y / G, s * a.z / G,
                      (r && r.beta || 0) * DEG, (r && r.gamma || 0) * DEG, (r && r.alpha || 0) * DEG);
  evCount++; if (!evT0) evT0 = t;
  if (evCount % 25 === 0) {
    $("rate").textContent = (1000 * evCount / (t - evT0)).toFixed(0);
    $("sensorVals").textContent = `acc (g):    ${v.slice(0, 3).map(n => n.toFixed(2).padStart(6)).join(" ")}\ngyro (rad/s): ${v.slice(3).map(n => n.toFixed(2).padStart(6)).join(" ")}`;
  }
  if (!last) { last = { t, v }; nextT = t; return; }
  while (nextT <= t) {                       // linear interpolation onto a 20 ms grid
    const w = (nextT - last.t) / Math.max(t - last.t, 1e-6);
    pushSample(last.v.map((x, i) => x + w * (v[i] - x)));
    nextT += DT;
  }
  last = { t, v };
}

function pushSample(row) {
  buf.push(row); if (buf.length > WIN) buf.shift();
  if (recording) { recording.rows.push(row); if (recording.rows.length >= 60 * FS) finishRecording(); else $("recStatus").textContent = `recording ${(recording.rows.length / FS).toFixed(0)} s`; }
  if (++sinceHop >= HOP && buf.length === WIN) { sinceHop = 0; classifyLive(); }
}

function classifyLive() {
  const p = HAR.predict(buf);
  probsHist.push(p); if (probsHist.length > 3) probsHist.shift();
  const avg = CLASSES.map((_, i) => probsHist.reduce((s, q) => s + q[i], 0) / probsHist.length);
  const best = avg.indexOf(Math.max(...avg));
  $("bigLabel").textContent = avg[best] < MIN_CONF ? "Not sure" : CLASSES[best];
  $("bigLabel").style.color = avg[best] < MIN_CONF ? "#666" : COLORS[best];
  renderBars($("bars"), avg);
  timeline.push(avg[best] < MIN_CONF ? -1 : best); if (timeline.length > 47) timeline.shift();   // ~60 s
  drawTimeline();
}

function drawTimeline() {
  const c = $("timeline"), ctx = c.getContext("2d"), w = c.width / 47;
  ctx.clearRect(0, 0, c.width, c.height);
  timeline.forEach((k, i) => { ctx.fillStyle = k < 0 ? "#ccc" : COLORS[k]; ctx.fillRect(i * w, 0, w - 1, c.height); });
}

$("startBtn").onclick = async () => {
  if (typeof DeviceMotionEvent === "undefined") { $("noSensor").classList.remove("hidden"); return; }
  if (typeof DeviceMotionEvent.requestPermission === "function") {        // iPhone / iPad
    try { if (await DeviceMotionEvent.requestPermission() !== "granted") { alertNo(); return; } } catch (e) { alertNo(); return; }
  }
  window.addEventListener("devicemotion", onMotion);
  running = true; $("startBtn").classList.add("hidden"); $("liveOut").classList.remove("hidden");
  setTimeout(() => { if (!evCount) $("noSensor").classList.remove("hidden"); }, 3000);
};
function alertNo() { $("noSensor").textContent = "Motion sensor permission was not granted. Reload the page to try again."; $("noSensor").classList.remove("hidden"); }
$("stopBtn").onclick = () => {
  window.removeEventListener("devicemotion", onMotion); running = false;
  buf = []; last = null; probsHist = []; sinceHop = 0;
  $("startBtn").classList.remove("hidden"); $("liveOut").classList.add("hidden");
};

$("recBtn").onclick = () => { recording = { label: $("recLabel").value, rows: [] }; $("recStatus").textContent = "recording 0 s"; };
function finishRecording() {
  const lines = ["t,ax,ay,az,gx,gy,gz,label"].concat(recording.rows.map((r, i) => [(i / FS).toFixed(2), ...r.map(v => v.toFixed(5)), recording.label].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  a.download = `activitylens_${recording.label.toLowerCase()}_${Date.now()}.csv`; a.click();
  $("recStatus").textContent = "saved"; recording = null;
}

// ---------------------------------------------------------------- samples & upload
function drawSignal(win) {
  const c = $("sigCanvas"), ctx = c.getContext("2d"), W = c.width, Hh = c.height / 2;
  ctx.clearRect(0, 0, W, c.height);
  const cols = ["#e53e3e", "#38a169", "#2b6cb0"];
  [[0, "acceleration (g)"], [3, "gyroscope (rad/s)"]].forEach(([off, name], row) => {
    const y0 = row * Hh, vals = win.flatMap(r => r.slice(off, off + 3)), lo = Math.min(...vals), hi = Math.max(...vals) + 1e-6;
    ctx.fillStyle = "#666"; ctx.font = "12px sans-serif"; ctx.fillText(name + "  x y z", 6, y0 + 14);
    for (let ch = 0; ch < 3; ch++) {
      ctx.strokeStyle = cols[ch]; ctx.beginPath();
      win.forEach((r, t) => { const x = 6 + t * (W - 12) / (win.length - 1), yy = y0 + 20 + (Hh - 28) * (1 - (r[off + ch] - lo) / (hi - lo)); t ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy); });
      ctx.stroke();
    }
  });
}

fetch("samples/samples.json").then(r => r.json()).then(S => {
  $("sampleBtns").innerHTML = S.map((s, i) => `<button data-i="${i}">${s.label}</button>`).join("");
  $("sampleBtns").querySelectorAll("button").forEach(b => b.onclick = () => {
    const s = S[+b.dataset.i]; drawSignal(s.window);
    const p = HAR.predict(s.window), best = p.indexOf(Math.max(...p));
    $("sampleOut").innerHTML = `<p>True activity: <b>${s.label}</b>. Model says: <b style="color:${COLORS[best]}">${CLASSES[best]}</b> (${(100 * p[best]).toFixed(0)}%).</p><div class="bars" id="sb"></div>`;
    renderBars($("sb"), p);
  });
}).catch(() => {});

$("csvFile").onchange = async e => {
  const text = await e.target.files[0].text();
  const lines = text.trim().split(/\r?\n/), head = lines[0].toLowerCase().split(",").map(s => s.trim());
  const idx = ["ax", "ay", "az", "gx", "gy", "gz"].map(k => head.indexOf(k));
  if (idx.some(i => i < 0)) { $("csvOut").textContent = "The file needs columns ax, ay, az, gx, gy, gz."; return; }
  const rows = lines.slice(1).map(l => { const p = l.split(","); return idx.map(i => parseFloat(p[i])); }).filter(r => r.every(Number.isFinite));
  if (rows.length < WIN) { $("csvOut").textContent = `Need at least ${WIN} rows (2.56 s at 50 Hz).`; return; }
  const counts = new Array(6).fill(0); let n = 0;
  for (let s = 0; s + WIN <= rows.length; s += HOP) { const p = HAR.predict(rows.slice(s, s + WIN)); counts[p.indexOf(Math.max(...p))]++; n++; }
  drawSignal(rows.slice(0, WIN));
  $("csvOut").innerHTML = `<p>${n} windows classified:</p><table>${CLASSES.map((c, i) => `<tr><td>${c}</td><td>${counts[i]}</td><td>${(100 * counts[i] / n).toFixed(0)}%</td></tr>`).join("")}</table>`;
};

// ---------------------------------------------------------------- results & model check
function drawChart(R) {
  const rows = R.methods.slice().sort((a, b) => b.mean - a.mean), H = 22, W = 640, L = 190, x0 = Math.min(...rows.map(r => r.lo)) - 0.02;
  const sx = v => L + (W - L - 60) * (v - x0) / (1 - x0);
  const fam = { "Feature-based": "#2b6cb0", "Raw signal": "#dd6b20", "Baseline": "#999" };
  let svg = `<svg viewBox="0 0 ${W} ${rows.length * H + 40}" width="100%" font-family="sans-serif" font-size="12">`;
  rows.forEach((r, i) => {
    const y = 10 + i * H;
    svg += `<text x="${L - 8}" y="${y + 13}" text-anchor="end">${r.name}</text>
      <line x1="${sx(r.lo)}" x2="${sx(r.hi)}" y1="${y + 9}" y2="${y + 9}" stroke="#333"/>
      <circle cx="${sx(r.mean)}" cy="${y + 9}" r="5" fill="${fam[r.family] || "#555"}"/>
      <text x="${W - 4}" y="${y + 13}" text-anchor="end" fill="#555">${r.mean.toFixed(3)}</text>`;
  });
  const yb = rows.length * H + 18;
  for (let t = Math.ceil(x0 * 20) / 20; t <= 1.0001; t += 0.05) svg += `<text x="${sx(t)}" y="${yb + 14}" text-anchor="middle" fill="#666">${t.toFixed(2)}</text><line x1="${sx(t)}" x2="${sx(t)}" y1="6" y2="${yb}" stroke="#eee"/>`;
  svg += `</svg>`;
  $("chart").innerHTML = svg + `<p class="small">${Object.entries(fam).map(([k, c]) => `<span style="color:${c}">&#9679;</span> ${k}`).join(" &nbsp; ")}</p>`;
  if (R.app) { $("testScore").textContent = R.app; }
}
fetch("results/summary.json").then(r => r.json()).then(drawChart).catch(() => { $("chart").textContent = "Results not available."; });

HAR.load("model/cnn6.json").then(M => {
  if (M.description) $("modelDesc").textContent = M.description;
  return fetch("model/check.json").then(r => r.json()).then(C => {
    let maxErr = 0;
    C.windows.forEach((w, i) => { const p = HAR.predict(w); p.forEach((v, j) => maxErr = Math.max(maxErr, Math.abs(v - C.probs[i][j]))); });
    $("checkStatus").textContent = maxErr < 1e-4 ? `passed (JavaScript matches Keras on ${C.windows.length} test windows, max difference ${maxErr.toExponential(1)})`
                                                 : `FAILED (max difference ${maxErr.toFixed(4)})`;
  });
}).catch(err => { $("checkStatus").textContent = "model failed to load"; console.error(err); });
