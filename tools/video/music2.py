"""Original calm piano-and-pad track, synthesized from scratch (no samples)."""
import numpy as np, sys
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfilt
sr = 44100; dur = float(sys.argv[1]) if len(sys.argv) > 1 else 115
bpm = 68; beat = 60 / bpm; bar = 4 * beat
t_all = np.arange(int(sr * dur)) / sr
L = np.zeros_like(t_all); Rr = np.zeros_like(t_all)
def midi(n): return 440 * 2 ** ((n - 69) / 12)
def piano(f, d, vel):
    n = int(sr * d); t = np.arange(n) / sr
    tone = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * f * k * t * (1 + 0.0004 * k * k)) * np.exp(-t * (1.2 + 0.9 * k)) for k in range(1, 7))
    att = np.minimum(1, t / 0.006)
    return vel * tone * att
def pad(f, d):
    n = int(sr * d); t = np.arange(n) / sr
    s = sum(np.sin(2 * np.pi * f * m * t + 0.3 * np.sin(2 * np.pi * 0.2 * t)) for m in (1, 1.003, 0.997)) / 3
    env = np.minimum(1, t / 1.5) * np.minimum(1, (d - t) / 1.5)
    return 0.05 * s * np.clip(env, 0, 1)
def add(sig, start, pan=0.5):
    i = max(0, int(start * sr)); j = min(len(L), i + len(sig))
    if j <= i: return
    s = sig[: j - i]
    L[i:j] += s * (1 - pan) * 2 ** 0.5 / 2 * 1.4; Rr[i:j] += s * pan * 2 ** 0.5 / 2 * 1.4
# progression: Cmaj7, Am7, Fmaj7, G6sus -> in C, soft
chords = [[48, 55, 64, 71], [45, 52, 60, 67], [41, 48, 57, 64], [43, 50, 59, 62]]
melody = [[76, None, 74, 72], [72, None, 69, None], [69, 72, None, 76], [74, None, None, None],
          [76, 79, 76, 74], [72, None, 69, 72], [69, None, 72, 74], [71, None, 67, None]]
rng = np.random.RandomState(3)
nbars = int(dur // bar) + 1
for b in range(nbars):
    t0 = b * bar; ch = chords[b % 4]
    for n in ch[:1]: add(pad(midi(n), bar + 1.5), t0, 0.5)
    for n in ch[1:]: add(pad(midi(n + 12), bar + 1.5), t0, 0.35 + 0.1 * ch.index(n))
    # arpeggio
    arp = [ch[0], ch[1], ch[2], ch[3], ch[2], ch[1], ch[2], ch[3]]
    for k, n in enumerate(arp):
        if b < 2 and k % 2: continue
        add(piano(midi(n), 3.0, 0.11 + 0.02 * rng.rand()), t0 + k * beat / 2 + 0.004 * rng.randn(), 0.3 + 0.4 * (k / 8))
    if 4 <= b < nbars - 3:
        for k, n in enumerate(melody[b % 8]):
            if n: add(piano(midi(n), 3.5, 0.16), t0 + k * beat + 0.006 * rng.randn(), 0.6)
# reverb
ir_t = np.arange(int(sr * 2.8)) / sr
for ch_i, sig in enumerate([L, Rr]):
    ir = np.random.RandomState(10 + ch_i).randn(len(ir_t)) * np.exp(-ir_t * 2.2); ir[0] = 0
    wet = fftconvolve(sig, ir)[: len(sig)] * 0.035
    if ch_i == 0: L = sig * 0.8 + wet
    else: Rr = sig * 0.8 + wet
sos = butter(2, 7000, "low", fs=sr, output="sos")
out = np.stack([sosfilt(sos, L), sosfilt(sos, Rr)], 1)
fade = np.minimum(1, t_all / 3) * np.minimum(1, (dur - t_all) / 5)
out *= fade[:, None]; out /= np.abs(out).max() / 0.7
wavfile.write("music2.wav", sr, (out * 32767).astype(np.int16)); print("ok", dur)
