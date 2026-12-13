# Builds continuous sensor streams from test-set windows (one person), in phone axes, for the demo.
import sys, json, numpy as np
sys.path.insert(0, "/tmp/har/repo"); import os; os.environ["HAR_DIR"] = "/tmp/har/data/UCI HAR Dataset"
import har_utils as H
R = H.load_raw(channels=6); X, y, s = R["X_test"], R["y_test"], R["s_test"]
G, RAD = 9.80665, 180 / np.pi
person = int(sys.argv[1]) if len(sys.argv) > 1 else 9
out = {}
for c in range(6):
    idx = np.where((s == person) & (y == c))[0][:8]           # consecutive 50%-overlap windows
    sig = np.concatenate([X[i, :64] for i in idx])              # ~10 s continuous signal, dataset axes
    ax, ay, az = -sig[:, 1] * G, sig[:, 0] * G, sig[:, 2] * G   # inverse of app.js toDataset()
    gx, gy, gz = -sig[:, 4], sig[:, 3], sig[:, 5]
    out[H.CLASSES[c]] = np.round(np.stack([ax, ay, az, gx * RAD, gy * RAD, gz * RAD], 1), 4).tolist()
json.dump(out, open("/tmp/har/video/stream.json", "w"))
print({k: len(v) for k, v in out.items()})
