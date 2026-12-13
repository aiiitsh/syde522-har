# %% [markdown]
# # SYDE 522 Final Project, Notebook 05: Final test and figures
# **Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca)
#
# **What's going on:**
# 1. For every method, pick the setting with the best mean **validation** macro-F1 from
#    notebooks 02 to 04 and save the choices to `best_settings.json`.
# 2. Only then load the 9 test people, retrain each best setting on all 21 training people
#    with several seeds, and score it once on the test people.
# 3. Make every figure for the paper, and export the small CNN for the ActivityLens app.

# %%
import os, sys, json, time, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore"); os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Perceptron, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.svm import LinearSVC, SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix, f1_score
import har_utils as H
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.bbox": "tight", "pdf.fonttype": 42})
R, FIG, DOCS = "../results", "../figures", "../docs"
os.makedirs(FIG, exist_ok=True)

# %% [markdown]
# ## 1. Choose the best setting of every method from validation results only

# %%
SOURCES = {  # display name: (csv, family, seeds used in the sweep)
    "Majority class": ("baselines", "Baseline", None), "Nearest centroid": ("baselines", "Baseline", None),
    "Perceptron": ("perceptron", "Feature-based", None), "Ridge regression": ("ridge", "Feature-based", None),
    "k-NN": ("knn", "Feature-based", None), "Linear SVM": ("linear_svm", "Feature-based", None),
    "RBF SVM": ("rbf_svm", "Feature-based", None), "MLP": ("mlp", "Feature-based", None),
    "Decision tree": ("tree", "Feature-based", None), "Random forest": ("forest", "Feature-based", None),
    "Gradient boosting": ("boosting", "Feature-based", None), "PCA/LDA + classifier": ("dimred", "Feature-based", None),
    "1-D CNN": ("cnn", "Raw signal", None), "LSTM": ("lstm", "Raw signal", None), "Simple RNN": ("rnn", "Raw signal", None),
    "Echo-state reservoir": ("esn", "Raw signal", None), "MiniRocket": ("minirocket", "Raw signal", None)}
best, val_rows = {}, []
for name, (csv, fam, _) in SOURCES.items():
    df = pd.read_csv(f"{R}/{csv}.csv")
    if csv == "baselines":
        df = df[df.p_model == ("majority" if name == "Majority class" else "nearest_centroid")]
    df["core"] = [json.dumps({k: v for k, v in json.loads(s).items() if k != "swept"}, sort_keys=True) for s in df.setting]
    df = df.drop_duplicates(["core", "seed", "fold"])
    g = df.groupby("core").macro_f1
    key = g.mean().idxmax()
    m, lo, hi = H.bootstrap_ci(df[df.core == key].macro_f1.values)
    best[name] = json.loads(key)
    val_rows.append({"method": name, "family": fam, "setting": key, "val_f1": m, "val_lo": lo, "val_hi": hi,
                     "val_trials": int(g.size()[key])})
VAL = pd.DataFrame(val_rows)
json.dump(best, open(f"{R}/best_settings.json", "w"), indent=1)
print(VAL[["method", "setting", "val_f1", "val_lo", "val_hi", "val_trials"]].to_string())

# %% [markdown]
# ## 2. Test once on the 9 held-out people
# Each method is retrained on all 21 training people. Neural networks hold 3 of the 21
# out only to decide when to stop training (early stopping). The test people are used
# here and nowhere else.

# %%
F, RAW = H.load_features(), H.load_raw(channels=9)
Xf, yf, Xft, yt, st = F["X_train"], F["y_train"], F["X_test"], F["y_test"], F["s_test"]
Xr, gr, Xrt = RAW["X_train"], RAW["s_train"], RAW["X_test"]

def feature_model(name, p, s):
    sc = StandardScaler()
    if name == "Majority class": return DummyClassifier(strategy="most_frequent")
    if name == "Nearest centroid": return make_pipeline(sc, NearestCentroid())
    if name == "Perceptron": return make_pipeline(sc, Perceptron(eta0=p["eta0"], max_iter=int(p["max_iter"]), alpha=p["alpha"], penalty="l2", tol=None, random_state=s))
    if name == "Ridge regression":
        steps = [sc]
        if p["pca"] != 561 or p["degree"] > 1: steps.append(PCA(min(p["pca"], 50) if p["degree"] > 1 else p["pca"], random_state=s))
        if p["degree"] > 1: steps += [PolynomialFeatures(p["degree"], include_bias=False), StandardScaler()]
        return make_pipeline(*steps, RidgeClassifier(alpha=p["alpha"]))
    if name == "k-NN":
        if p["metric"] == "mahalanobis": return make_pipeline(sc, PCA(100, whiten=True, random_state=s), KNeighborsClassifier(int(p["k"]), weights=p["weights"]))
        return make_pipeline(sc, KNeighborsClassifier(int(p["k"]), metric=p["metric"], weights=p["weights"]))
    if name == "Linear SVM": return make_pipeline(sc, LinearSVC(C=p["C"], dual=False, max_iter=2000, random_state=s))
    if name == "RBF SVM": return make_pipeline(sc, SVC(C=p["C"], gamma=p["gamma"], kernel=p["kernel"], degree=3))
    if name == "MLP": return make_pipeline(sc, MLPClassifier((int(p["units"]),) * int(p["layers"]), alpha=p["alpha"], learning_rate_init=p["lr"], early_stopping=True, max_iter=200, random_state=s))
    if name == "Decision tree": return DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=int(p["min_leaf"]), criterion=p["criterion"], random_state=s)
    if name == "Random forest": return RandomForestClassifier(int(p["n_trees"]), max_depth=p["max_depth"], max_features=p["max_features"], n_jobs=4, random_state=s)
    if name == "Gradient boosting": return HistGradientBoostingClassifier(learning_rate=p["lr"], max_depth=p["max_depth"], max_iter=int(p["n_iter"]), random_state=s)
    if name == "PCA/LDA + classifier":
        dr = PCA(int(p["n"]), random_state=s) if p["method"] == "pca" else LinearDiscriminantAnalysis(n_components=int(p["n"]))
        clf = {"knn": KNeighborsClassifier(5), "svm": SVC(C=10.0, gamma="scale"), "mlp": MLPClassifier((128,), early_stopping=True, max_iter=200, random_state=s)}[p["clf"]]
        return make_pipeline(sc, dr, clf)

exec(open("03_sequence_models.py").read().split("# %% [markdown]\n# ## 1-D convolutional")[0].split("D = H.load_raw")[0])  # imports only
from tensorflow import keras
from tensorflow.keras import layers

def build_seq(name, p, seed, n_ch=9):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((128, n_ch)); h = inp
    if name == "1-D CNN":
        for i in range(int(p["layers"])):
            h = layers.Conv1D(int(p["filters"]), int(p["kernel"]), padding="same", activation="relu")(h); h = layers.MaxPooling1D(2)(h)
        h = layers.GlobalAveragePooling1D()(h); h = layers.Dropout(p["dropout"])(h)
    elif name == "LSTM":
        for i in range(int(p["layers"])):
            h = layers.LSTM(int(p["units"]), return_sequences=i < int(p["layers"]) - 1)(h); h = layers.Dropout(p["dropout"])(h)
    elif name == "Simple RNN":
        h = layers.Lambda(lambda z: z[:, ::int(p["step"])])(h)
        for i in range(int(p["layers"])):
            h = layers.SimpleRNN(int(p["units"]), return_sequences=i < int(p["layers"]) - 1)(h)
    return keras.Model(inp, layers.Dense(6, activation="softmax")(h))

def fit_seq(model, Xtr, ytr, g_tr, seed, epochs, batch):
    tr, es = H.subject_folds(g_tr, 7, seed)[0]          # 3 people only for early stopping
    mu, sd = Xtr[tr].mean(axis=(0, 1)), Xtr[tr].std(axis=(0, 1)) + 1e-8
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    model.fit((Xtr[tr] - mu) / sd, ytr[tr], validation_data=((Xtr[es] - mu) / sd, ytr[es]), epochs=epochs, batch_size=batch, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return mu, sd

esn_src = open("03_sequence_models.py").read()
exec(esn_src[esn_src.index("class ESN"):esn_src.index("esn = H.run_sweep")])
mr_src = open("04_extras.py").read()
exec(mr_src[mr_src.index("class MiniRocketClf"):mr_src.index("mr = H.run_sweep")])

TEST_CSV = f"{R}/test_results.csv"
done = set(pd.read_csv(TEST_CSV)[["method", "seed"]].itertuples(index=False, name=None)) if os.path.exists(TEST_CSV) else set()
PRED_DIR = f"{R}/test_predictions"; os.makedirs(PRED_DIR, exist_ok=True)
for name, (csv, fam, _) in SOURCES.items():
    p = best[name]
    n_seeds = 5 if name in ("LSTM", "Simple RNN", "MiniRocket") else 10
    for seed in range(n_seeds):
        if (name, seed) in done: continue
        t0 = time.time()
        if fam != "Raw signal":
            m = feature_model(name, p, seed).fit(Xf, yf); fit_s = time.time() - t0
            t1 = time.time(); pred = m.predict(Xft); pred_s = time.time() - t1
        elif name == "Echo-state reservoir":
            m = ESN(int(p["size"]), p["radius"], p["scaling"], seed).fit(Xr, yf); fit_s = time.time() - t0
            t1 = time.time(); pred = m.predict(Xrt); pred_s = time.time() - t1
        elif name == "MiniRocket":
            m = MiniRocketClf(int(p["kernels"]), seed).fit(Xr, yf); fit_s = time.time() - t0
            t1 = time.time(); pred = m.predict(Xrt); pred_s = time.time() - t1
        else:
            m = build_seq(name, p, seed)
            mu, sd = fit_seq(m, Xr, yf, gr, seed, 40 if name == "1-D CNN" else 25, 64 if name == "1-D CNN" else 128); fit_s = time.time() - t0
            t1 = time.time(); pred = m.predict((Xrt - mu) / sd, verbose=0, batch_size=512).argmax(1); pred_s = time.time() - t1
        np.save(f"{PRED_DIR}/{csv}_{name.replace(' ', '_').replace('/', '-')}_{seed}.npy", pred)
        row = {"method": name, "family": fam, "seed": seed, "fit_s": fit_s, "ms_per_window": 1000 * pred_s / len(yt), **H.evaluate(yt, pred)}
        pd.DataFrame([row]).to_csv(TEST_CSV, mode="a", header=not os.path.exists(TEST_CSV), index=False)
TEST = pd.read_csv(TEST_CSV)
print(TEST.groupby("method")[["accuracy", "macro_f1"]].mean().sort_values("macro_f1").round(4))
