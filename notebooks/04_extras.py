# %% [markdown]
# # SYDE 522 Final Project, Notebook 04: Extras beyond the course
# **Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca)
#
# **What's going on:**
# 1. **MiniRocket** (Dempster et al., 2021): thousands of random convolution kernels with
#    a linear readout. Like a reservoir, the features are random and only the readout learns.
# 2. **Data augmentation** for the CNN (Lecture 12): jitter, scaling and rotation. We test on
#    normal validation people and on the same people with the phone rotated, which is
#    what happens when someone carries the phone differently.
# 3. **Learning curves:** how performance grows with the number of training people.

# %%
import os, sys, time, json, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore"); os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sktime.transformations.panel.rocket import MiniRocketMultivariate
import har_utils as H

RAW = H.load_raw(channels=9); FEAT = H.load_features()
X, y, g = RAW["X_train"], RAW["y_train"], RAW["s_train"]
R = "../results"; SEEDS = range(5)

# %% [markdown]
# ## MiniRocket

# %%
class MiniRocketClf:
    def __init__(self, k, seed): self.k, self.seed = k, seed
    def fit(self, X, y):
        self.tf = MiniRocketMultivariate(num_kernels=self.k, random_state=self.seed)
        F = self.tf.fit_transform(np.transpose(X, (0, 2, 1)))
        self.clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))).fit(F, y); return self
    def predict(self, X):
        return self.clf.predict(self.tf.transform(np.transpose(X, (0, 2, 1))))
mr = H.run_sweep(lambda p, s: MiniRocketClf(p["kernels"], s),
                 H.one_at_a_time({"kernels": 10000}, {"kernels": [1000, 5000, 10000]}),
                 X, y, g, f"{R}/minirocket.csv", seeds=SEEDS, folds_per_seed=1, n_jobs=1, tag="minirocket")
print(H.summarize(mr, "p_kernels").round(3))

# %% [markdown]
# ## Data augmentation for the CNN
# Rotation turns all three sensor triplets by the same random rotation: any angle around
# the body's vertical axis (x in this dataset) plus up to 15 degrees of tilt.

# %%
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def rot_matrix(rng, max_tilt=15):
    a = rng.uniform(-np.pi, np.pi); b, c = np.deg2rad(rng.uniform(-max_tilt, max_tilt, 2))
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return (Rx @ Ry @ Rz).astype(np.float32)

def rotate(Xw, rng):
    out = Xw.copy()
    for i in range(len(Xw)):
        Rm = rot_matrix(rng)
        for k in range(0, Xw.shape[2], 3):
            out[i, :, k:k + 3] = Xw[i, :, k:k + 3] @ Rm.T
    return out

def augment(Xw, kind, rng):
    if kind == "jitter":  return Xw + rng.normal(0, 0.05, Xw.shape).astype(np.float32) * Xw.std(axis=(0, 1))
    if kind == "scaling": return Xw * rng.uniform(0.9, 1.1, (len(Xw), 1, Xw.shape[2])).astype(np.float32)
    if kind == "rotation": return rotate(Xw, rng)
    return Xw

cnn_df = pd.read_csv(f"{R}/cnn.csv")
best = json.loads(cnn_df.groupby("setting").macro_f1.mean().idxmax()); best.pop("swept", None)
print("best CNN setting from notebook 03:", best)

def make_cnn(p, seed, n_ch):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((128, n_ch)); h = inp
    for i in range(p["layers"]):
        h = layers.Conv1D(p["filters"], p["kernel"], padding="same", activation="relu")(h)
        h = layers.MaxPooling1D(2)(h)
    h = layers.GlobalAveragePooling1D()(h); h = layers.Dropout(p["dropout"])(h)
    return keras.Model(inp, layers.Dense(6, activation="softmax")(h))

def train_cnn(p, Xtr, ytr, g_tr, seed, aug="none", epochs=40, es_people=None):
    """Early stopping uses 3 people from the training set (or es_people if given),
    never the validation people."""
    rng = np.random.RandomState(seed)
    if es_people is None:
        tr_i, es_i = H.subject_folds(g_tr, 6, seed)[0]
        Xes, yes = Xtr[es_i], ytr[es_i]; Xtr, ytr = Xtr[tr_i], ytr[tr_i]
    else:
        Xes, yes = es_people
    Xtr = np.concatenate([Xtr, augment(Xtr, aug, rng)]) if aug != "none" else Xtr
    ytr = np.concatenate([ytr, ytr]) if aug != "none" else ytr
    mu, sd = Xtr.mean(axis=(0, 1)), Xtr.std(axis=(0, 1)) + 1e-8
    m = make_cnn(p, seed, Xtr.shape[2])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    m.fit((Xtr - mu) / sd, ytr, validation_data=((Xes - mu) / sd, yes), epochs=epochs, batch_size=64, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return m, mu, sd

aug_csv = f"{R}/augmentation.csv"
done = set(pd.read_csv(aug_csv)[["aug", "seed"]].itertuples(index=False, name=None)) if os.path.exists(aug_csv) else set()
for aug in ["none", "jitter", "scaling", "rotation"]:
    for seed in SEEDS:
        if (aug, seed) in done: continue
        tr, va = H.subject_folds(g, 7, seed)[0]
        m, mu, sd = train_cnn(best, X[tr], y[tr], g[tr], seed, aug)
        rows = []
        for test_kind in ["normal", "rotated"]:
            Xv = X[va] if test_kind == "normal" else rotate(X[va], np.random.RandomState(100 + seed))
            pred = m.predict((Xv - mu) / sd, verbose=0).argmax(1)
            rows.append({"aug": aug, "seed": seed, "test": test_kind, **H.evaluate(y[va], pred)})
        pd.DataFrame(rows).to_csv(aug_csv, mode="a", header=not os.path.exists(aug_csv), index=False)
aug_df = pd.read_csv(aug_csv)
print(H.summarize(aug_df, ["aug", "test"]).round(3))

# %% [markdown]
# ## Learning curves: number of training people
# For each seed, 3 people are held out for validation. Of the remaining 18 people, 3 are
# kept aside for the CNN's early stopping, and every model is trained on the first n of
# the other 15 people.

# %%
lc_csv = f"{R}/learning_curves.csv"
done = set(pd.read_csv(lc_csv)[["model", "n_people", "seed"]].itertuples(index=False, name=None)) if os.path.exists(lc_csv) else set()
Xf = FEAT["X_train"]
for seed in SEEDS:
    tr_all, va = H.subject_folds(g, 7, seed)[0]
    people = np.random.RandomState(seed).permutation(np.unique(g[tr_all]))
    es_idx = np.where(np.isin(g, people[15:]))[0]
    for n in [3, 6, 9, 12, 15]:
        tr = np.where(np.isin(g, people[:n]))[0]
        for name in ["RBF SVM", "MLP", "CNN", "MiniRocket"]:
            if (name, n, seed) in done: continue
            t0 = time.time()
            if name == "RBF SVM":
                pred = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")).fit(Xf[tr], y[tr]).predict(Xf[va])
            elif name == "MLP":
                pred = make_pipeline(StandardScaler(), MLPClassifier((128,), early_stopping=True, max_iter=200, random_state=seed)).fit(Xf[tr], y[tr]).predict(Xf[va])
            elif name == "CNN":
                m, mu, sd = train_cnn(best, X[tr], y[tr], g[tr], seed, es_people=(X[es_idx], y[es_idx]))
                pred = m.predict((X[va] - mu) / sd, verbose=0).argmax(1)
            else:
                pred = MiniRocketClf(10000, seed).fit(X[tr], y[tr]).predict(X[va])
            row = {"model": name, "n_people": n, "seed": seed, "fit_s": time.time() - t0, **H.evaluate(y[va], pred)}
            pd.DataFrame([row]).to_csv(lc_csv, mode="a", header=not os.path.exists(lc_csv), index=False)
lc = pd.read_csv(lc_csv)
print(lc.groupby(["model", "n_people"]).macro_f1.mean().unstack().round(3))
