# Original slow ambient music, synthesised from scratch (no samples, no copyright).
import numpy as np, wave, sys
sr, dur = 44100, float(sys.argv[1]) if len(sys.argv) > 1 else 100
t = np.arange(int(sr * dur)) / sr
def note(f): return 440 * 2 ** ((f - 69) / 12)
chords = [[57, 60, 64, 69], [53, 57, 60, 65], [48, 52, 55, 60], [55, 59, 62, 67]]   # Am F C G
bar = 8.0
out = np.zeros_like(t)
for i in range(int(dur // bar) + 1):
    t0 = i * bar; m = (t >= t0) & (t < t0 + bar + 2)
    tt = t[m] - t0
    env = np.minimum(tt / 2.5, 1) * np.exp(-np.maximum(tt - bar + 1.5, 0) / 1.2)
    for n in chords[i % 4]:
        f = note(n)
        for det, amp in [(1.0, .5), (1.003, .25), (0.997, .25), (2.0, .08)]:
            out[m] += amp * env * np.sin(2 * np.pi * f * det * tt + 0.3 * np.sin(2 * np.pi * 0.2 * tt))
    # soft melody note
    mel = chords[i % 4][-1] + 12
    for k, off in enumerate([0, 3, 5.5]):
        mm = (tt >= off) & (tt < off + 2.5)
        e2 = np.where(mm, np.sin(np.pi * np.clip((tt - off) / 2.5, 0, 1)) ** 2, 0)
        out[m] += 0.12 * e2 * np.sin(2 * np.pi * note(mel - [0, 3, 5][k]) * tt)
# simple reverb
d = int(0.23 * sr)
for k in range(1, 6):
    out[d * k:] += out[:-d * k] * (0.35 ** k)
out *= np.minimum(1, t / 3) * np.minimum(1, (dur - t) / 4)
out = out / np.abs(out).max() * 0.5
st = np.stack([out, np.roll(out, 300)], 1)
with wave.open(sys.argv[2] if len(sys.argv) > 2 else "music.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((st * 32767).astype(np.int16).tobytes())
