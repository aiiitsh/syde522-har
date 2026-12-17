# %% [markdown]
# # SYDE 522 Final Project, Notebook 03: Sequence models on the raw signals
# **Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca)
#
# **What's going on:** these models read the raw 128 x 9 sensor windows directly
# and have to learn their own features. Each trial uses 18 people for training and validates
# on 3 different people (a new group for each of 5 seeds). Networks use Adam and
# stop early when the loss on 3 further people, taken from the 18 training people,
# stops improving (Lecture 9), so epochs and batch size are not tuned. The 3
# validation people are only used to score the trained model.

# %%
import os, sys, time, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
import har_utils as H

D = H.load_raw(channels=9)
X, y, g = D["X_train"], D["y_train"], D["s_train"]
R = "../results"; os.makedirs(R, exist_ok=True)
SEEDS = range(5)
print(X.shape)

def standardise(Xtr, Xva):
    mu, sd = Xtr.mean(axis=(0, 1)), Xtr.std(axis=(0, 1)) + 1e-8
    return (Xtr - mu) / sd, (Xva - mu) / sd

def keras_fit_predict(model, Xtr, ytr, Xva, yva, g_tr=None, epochs=40, batch=64):
    """Train with early stopping on 3 people taken from the TRAINING fold, then score the
    validation people. The validation people are never used during training."""
    tr, es = H.subject_folds(g_tr, 6, 0)[0]          # 15 people train, 3 people early stopping
    Xa, Xes = standardise(Xtr[tr], Xtr[es])
    _, Xv = standardise(Xtr[tr], Xva)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    cb = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    t0 = time.time()
    model.fit(Xa, ytr[tr], validation_data=(Xes, ytr[es]), epochs=epochs, batch_size=batch, callbacks=[cb], verbose=0)
    fit_s = time.time() - t0
    t1 = time.time(); pred = model.predict(Xv, verbose=0, batch_size=512).argmax(1); pred_s = time.time() - t1
    return pred, fit_s, pred_s

def sweep(name, make, defaults, grid, fit_predict):
    settings = H.one_at_a_time(defaults, grid)
    df = H.run_sweep(make, settings, X, y, g, f"{R}/{name}.csv", seeds=SEEDS, folds_per_seed=1,
                     fit_predict=fit_predict, n_jobs=1, tag=name)
    for p in grid:
        s = H.summarize(df[df.p_swept == p], f"p_{p}")
        print(f"{name} | {p}:", ", ".join(f"{a}: {m:.3f} [{lo:.3f}, {hi:.3f}]" for a, m, lo, hi in s[[f'p_{p}','mean','lo','hi']].values))
    return df

# %% [markdown]
# ## 1-D convolutional network (Lecture 12)
# Conv1D -> ReLU -> MaxPool, repeated, then global average pooling, dropout and a
# softmax layer. The filters slide along time, sharing weights (Lecture 12).

# %%
def make_cnn(p, seed, n_ch=9):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((128, n_ch)); h = inp
    for i in range(p["layers"]):
        h = layers.Conv1D(p["filters"], p["kernel"], padding="same", activation="relu")(h)
        h = layers.MaxPooling1D(2)(h)
    h = layers.GlobalAveragePooling1D()(h)
    h = layers.Dropout(p["dropout"])(h)
    return keras.Model(inp, layers.Dense(6, activation="softmax")(h))
cnn = sweep("cnn", make_cnn, {"filters": 32, "kernel": 5, "layers": 2, "dropout": 0.2},
    {"filters": [8, 16, 32, 64, 128], "kernel": [3, 5, 7, 9, 11], "layers": [1, 2, 3], "dropout": [0.0, 0.2, 0.4, 0.6]},
    keras_fit_predict)

# %% [markdown]
# ## Echo-state reservoir (Lecture 11)
# A fixed random recurrent network: only the linear readout (ridge regression) is
# trained. The spectral radius sets how long the reservoir "remembers" past inputs;
# above 1 it can become unstable.

# %%
class ESN:
    def __init__(self, size, radius, scaling, seed, density=0.1):
        rng = np.random.RandomState(seed)
        W = rng.uniform(-1, 1, (size, size)) * (rng.rand(size, size) < density)
        W *= radius / np.max(np.abs(np.linalg.eigvals(W)))
        self.W, self.Win = W.astype(np.float32), (scaling * rng.uniform(-1, 1, (9, size))).astype(np.float32)
        self.scaler, self.readout = StandardScaler(), RidgeClassifier(alpha=1.0)
    def features(self, Xs):
        x = np.zeros((len(Xs), self.W.shape[0]), np.float32); total = np.zeros_like(x)
        for t in range(Xs.shape[1]):
            x = np.tanh(Xs[:, t] @ self.Win + x @ self.W); total += x
        return np.hstack([total / Xs.shape[1], x])
    def fit(self, X, y):
        self.mu, self.sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
        F = self.scaler.fit_transform(self.features((X - self.mu) / self.sd)); self.readout.fit(F, y); return self
    def predict(self, X):
        return self.readout.predict(self.scaler.transform(self.features((X - self.mu) / self.sd)))
esn = H.run_sweep(lambda p, s: ESN(p["size"], p["radius"], p["scaling"], s),
    H.one_at_a_time({"size": 300, "radius": 0.9, "scaling": 1.0},
                    {"size": [50, 100, 300, 1000], "radius": [0.5, 0.8, 0.9, 0.99, 1.2], "scaling": [0.1, 0.5, 1.0, 2.0]}),
    X, y, g, f"{R}/esn.csv", seeds=SEEDS, folds_per_seed=1, n_jobs=2, tag="esn")
for p in ["size", "radius", "scaling"]:
    print("esn |", p, H.summarize(esn[esn.p_swept == p], f"p_{p}").round(3).values.tolist())

# %% [markdown]
# ## LSTM (Lecture 11)
# Gated memory cells that can keep information over many time steps.

# %%
def make_lstm(p, seed):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((128, 9)); h = inp
    for i in range(p["layers"]):
        h = layers.LSTM(p["units"], return_sequences=i < p["layers"] - 1)(h)
        h = layers.Dropout(p["dropout"])(h)
    return keras.Model(inp, layers.Dense(6, activation="softmax")(h))
lstm = sweep("lstm", make_lstm, {"units": 64, "layers": 1, "dropout": 0.0},
    {"units": [16, 32, 64, 128], "layers": [1, 2], "dropout": [0.0, 0.2, 0.5]},
    lambda m, a, b, c, d, g_tr: keras_fit_predict(m, a, b, c, d, g_tr, epochs=25, batch=128))

# %% [markdown]
# ## Simple RNN (Lecture 11)
# A plain recurrent layer trained with backprop through time. The third parameter
# keeps every 1st, 2nd or 4th sample, which changes the sequence length the
# gradient must travel through (the vanishing-gradient problem).

# %%
def make_rnn(p, seed):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((128, 9)); h = layers.Lambda(lambda z: z[:, ::p["step"]])(inp)
    for i in range(p["layers"]):
        h = layers.SimpleRNN(p["units"], return_sequences=i < p["layers"] - 1)(h)
    return keras.Model(inp, layers.Dense(6, activation="softmax")(h))
rnn = sweep("rnn", make_rnn, {"units": 64, "layers": 1, "step": 2},
    {"units": [16, 32, 64, 128], "layers": [1, 2], "step": [1, 2, 4]},
    lambda m, a, b, c, d, g_tr: keras_fit_predict(m, a, b, c, d, g_tr, epochs=30, batch=128))
