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
from sklearn.linear_model import RidgeClassifierCV
from sktime.transformations.panel.rocket import MiniRocketMultivariate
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

# %% [markdown]
# ## 3. Summary table with confidence intervals
# Two kinds of uncertainty: the spread over seeds, and a bootstrap over the 9 test people
# (resampling whole people), which shows how much the score depends on who is tested.

# %%
import glob
def person_bootstrap(method_csv, method, n=1000, seed=0):
    files = sorted(glob.glob(f"{PRED_DIR}/{method_csv}_{method.replace(' ', '_').replace('/', '-')}_*.npy"))
    preds = np.stack([np.load(f) for f in files])          # seeds x windows
    people = np.unique(st); rng = np.random.RandomState(seed); vals = []
    for _ in range(n):
        pick = rng.choice(people, len(people), replace=True)
        idx = np.concatenate([np.where(st == p)[0] for p in pick])
        vals.append(np.mean([f1_score(yt[idx], pr[idx], average="macro") for pr in preds]))
    return np.percentile(vals, [2.5, 97.5])

rows = []
for name, (csv, fam, _) in SOURCES.items():
    d = TEST[TEST.method == name]
    lo, hi = person_bootstrap(csv, name)
    rows.append({"method": name, "family": fam, "test_f1": d.macro_f1.mean(), "seed_sd": d.macro_f1.std(ddof=1),
                 "lo": lo, "hi": hi, "test_acc": d.accuracy.mean(), "n_seeds": len(d),
                 "fit_s": d.fit_s.mean(), "ms_per_window": d.ms_per_window.mean()})
SUM = pd.DataFrame(rows).merge(VAL[["method", "setting", "val_f1", "val_lo", "val_hi", "val_trials"]], on="method").sort_values("test_f1", ascending=False)
SUM.to_csv(f"{R}/summary.csv", index=False)
print(SUM[["method", "val_f1", "test_f1", "lo", "hi", "seed_sd", "test_acc", "fit_s", "ms_per_window"]].round(4).to_string())

# per-person (fairness): worst test person for the top methods
pp = []
for name in SUM.method.head(6):
    csv = SOURCES[name][0]
    files = sorted(glob.glob(f"{PRED_DIR}/{csv}_{name.replace(' ', '_').replace('/', '-')}_*.npy"))
    preds = np.stack([np.load(f) for f in files])
    for p in np.unique(st):
        m = st == p
        pp.append({"method": name, "person": p, "f1": np.mean([f1_score(yt[m], pr[m], average="macro") for pr in preds])})
PP = pd.DataFrame(pp); PP.to_csv(f"{R}/per_person.csv", index=False)
print(PP.groupby("method").f1.agg(["min", "mean", "max"]).round(3))

# paired comparison of the top 3 (same seeds)
top = SUM.method.head(3).tolist()
for a in range(3):
    for b in range(a + 1, 3):
        x = TEST[TEST.method == top[a]].sort_values("seed").macro_f1.values
        z = TEST[TEST.method == top[b]].sort_values("seed").macro_f1.values
        k = min(len(x), len(z))
        if np.allclose(x[:k], z[:k]): print(top[a], "vs", top[b], ": identical"); continue
        print(f"{top[a]} vs {top[b]}: mean difference {np.mean(x[:k]-z[:k]):+.4f}, Wilcoxon p = {stats.wilcoxon(x[:k], z[:k]).pvalue:.3f}")

# %% [markdown]
# ## 4. Figures

# %%
DISP = {"PCA/LDA + classifier": "LDA (5 dims) + MLP"}
disp = lambda m: DISP.get(m, m)
FAM_COL = {"Feature-based": "#2b6cb0", "Raw signal": "#dd6b20", "Baseline": "#8a8a8a"}
S = SUM[SUM.method != "Majority class"].sort_values("test_f1")
fig, ax = plt.subplots(figsize=(3.5, 3.6))
yy = np.arange(len(S))
for i, r in enumerate(S.itertuples()):
    ax.errorbar(r.test_f1, i, xerr=[[r.test_f1 - r.lo], [r.hi - r.test_f1]], fmt="o", color=FAM_COL[r.family], capsize=2, ms=4)
ax.set_yticks(yy); ax.set_yticklabels([disp(m) for m in S.method]); ax.set_xlabel("Test macro-F1 (9 unseen people)")
ax.grid(axis="x", alpha=.3)
for f, c in FAM_COL.items(): ax.plot([], [], "o", color=c, label=f)
ax.legend(loc="lower right", fontsize=7)
plt.savefig(f"{FIG}/fig1_comparison.pdf"); plt.savefig(f"{FIG}/fig1_comparison.png", dpi=200); plt.show()

# %%
def sweep_panel(ax, csv, param, label, logx=False, defaults_only=True):
    df = pd.read_csv(f"{R}/{csv}.csv")
    H.plot_sweep(df[df.p_swept == param], param, ax, logx=logx)
    ax.set_xlabel(label); ax.set_title("")
panels = [("knn", "k", "k-NN: neighbours k", True), ("linear_svm", "C", "Linear SVM: C", True),
          ("mlp", "units", "MLP: hidden units", True), ("forest", "n_trees", "Random forest: number of trees", True),
          ("cnn", "filters", "CNN: filters per layer", True), ("esn", "radius", "Reservoir: spectral radius", False)]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
for ax, (csv, p, lab, lg) in zip(axes.ravel(), panels):
    try: sweep_panel(ax, csv, p, lab, lg)
    except Exception as e: ax.set_title(f"{csv}: {e}")
for ax in axes[:, 1:].ravel(): ax.set_ylabel("")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_sweeps.pdf"); plt.savefig(f"{FIG}/fig2_sweeps.png", dpi=200); plt.show()

# %%
grid = pd.read_csv(f"{R}/rbf_svm_grid.csv")
hm = grid.groupby(["p_C", "p_gamma"]).macro_f1.mean().unstack()
hm.columns = [float(c) for c in hm.columns]; hm = hm[sorted(hm.columns)]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
im = ax.imshow(hm.values, cmap="viridis", origin="lower", aspect="auto")
ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels([f"{c:g}" for c in hm.columns])
ax.set_yticks(range(hm.shape[0])); ax.set_yticklabels([f"{c:g}" for c in hm.index])
ax.set_xlabel("RBF width $\\gamma$"); ax.set_ylabel("Cost C")
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax.text(j, i, f"{hm.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if hm.values[i, j] < hm.values.max() - 0.15 else "k")
plt.colorbar(im, ax=ax, label="Validation macro-F1")
plt.savefig(f"{FIG}/fig3_svm_heatmap.pdf"); plt.show()

# %%
best_feat = SUM[SUM.family == "Feature-based"].method.iloc[0]
best_raw = SUM[SUM.family == "Raw signal"].method.iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, name in zip(axes, [best_feat, best_raw]):
    csv = SOURCES[name][0]
    pred = np.load(sorted(glob.glob(f"{PRED_DIR}/{csv}_{name.replace(' ', '_').replace('/', '-')}_*.npy"))[0])
    cm = confusion_matrix(yt, pred, normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{100*cm[i, j]:.0f}", ha="center", va="center", fontsize=7, color="w" if cm[i, j] > .5 else "k")
    ax.set_xticks(range(6)); ax.set_xticklabels(H.CLASSES, rotation=40, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(H.CLASSES)
    ax.set_xlabel("Predicted"); ax.set_title(f"{disp(name)} (% of true class)")
axes[0].set_ylabel("True")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_confusion.pdf"); plt.show()

# %%
lc = pd.read_csv(f"{R}/learning_curves.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for name, c in zip(["RBF SVM", "MLP", "CNN", "MiniRocket"], ["#2b6cb0", "#38a169", "#dd6b20", "#805ad5"]):
    d = H.summarize(lc[lc.model == name], "n_people")
    d = d.sort_values("n_people")
    ax.plot(d.n_people, d["mean"], "o-", color=c, label=name, ms=3); ax.fill_between(d.n_people, d.lo, d.hi, color=c, alpha=.2)
ax.set_xlabel("Number of training people"); ax.set_ylabel("Validation macro-F1"); ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.savefig(f"{FIG}/fig5_learning_curves.pdf"); plt.show()

# %%
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for r in SUM[SUM.method != "Majority class"].itertuples():
    ax.scatter(r.ms_per_window, r.test_f1, color=FAM_COL[r.family], s=18)
    off = {"Ridge regression": (-62, -9), "Linear SVM": (4, -8), "PCA/LDA + classifier": (-20, 6), "Perceptron": (-48, -3), "MLP": (4, -5)}.get(r.method, (3, 2))
    ax.annotate(disp(r.method), (r.ms_per_window, r.test_f1), fontsize=6, xytext=off, textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Prediction time per window (ms, log scale)"); ax.set_ylabel("Test macro-F1"); ax.grid(alpha=.3)
plt.savefig(f"{FIG}/fig6_cost.pdf"); plt.show()

# %%
aug = pd.read_csv(f"{R}/augmentation.csv")
A = H.summarize(aug, ["aug", "test"])
fig, ax = plt.subplots(figsize=(3.5, 2.4))
order = ["none", "jitter", "scaling", "rotation"]
for k, (t, c) in enumerate([("normal", "#2b6cb0"), ("rotated", "#dd6b20")]):
    d = A[A.test == t].set_index("aug").loc[order]
    x = np.arange(4) + (k - .5) * .3
    ax.bar(x, d["mean"], .3, yerr=[d["mean"] - d.lo, d.hi - d["mean"]], color=c, capsize=2,
           label="validation people" if t == "normal" else "same people, phone rotated")
ax.set_xticks(range(4)); ax.set_xticklabels(["none", "jitter", "scaling", "rotation"]); ax.set_xlabel("Training augmentation")
ax.set_ylabel("Validation macro-F1"); ax.set_ylim(0.3, 1.0); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2); ax.grid(axis="y", alpha=.3)
plt.savefig(f"{FIG}/fig7_augmentation.pdf"); plt.show()

# %% [markdown]
# ### Appendix figures: every parameter sweep
# One panel per varied parameter (mean validation macro-F1 with a 95% bootstrap band,
# other parameters at their defaults). These back up the "Effect of parameters" section.

# %%
PRETTY = {"eta0": "learning rate", "max_iter": "epochs", "alpha": "L2 penalty", "pca": "PCA components", "degree": "poly. degree",
          "k": "neighbours k", "metric": "distance", "weights": "vote weights", "C": "cost C", "gamma": "RBF width γ", "kernel": "kernel",
          "units": "hidden units", "layers": "layers", "lr": "learning rate", "max_depth": "max depth", "min_leaf": "min leaf size",
          "criterion": "criterion", "n_trees": "number of trees", "max_features": "features per split", "n_iter": "iterations",
          "filters": "filters per layer", "dropout": "dropout", "step": "time step", "size": "reservoir size",
          "radius": "spectral radius", "scaling": "input scale", "kernels": "random kernels"}
SWEEPS_FEAT = [("Perceptron", "perceptron", ["eta0", "max_iter", "alpha"]), ("Ridge", "ridge", ["alpha", "degree", "pca"]),
               ("k-NN", "knn", ["k", "metric", "weights"]), ("Linear SVM", "linear_svm", ["C"]),
               ("Kernel SVM", "rbf_svm", ["C", "gamma", "kernel"]), ("MLP", "mlp", ["units", "layers", "alpha", "lr"]),
               ("Tree", "tree", ["max_depth", "min_leaf", "criterion"]), ("Forest", "forest", ["n_trees", "max_depth", "max_features"]),
               ("Boosting", "boosting", ["lr", "max_depth", "n_iter"])]
SWEEPS_RAW = [("1-D CNN", "cnn", ["filters", "kernel", "layers", "dropout"]), ("LSTM", "lstm", ["units", "layers", "dropout"]),
              ("RNN", "rnn", ["units", "layers", "step"]), ("Reservoir", "esn", ["size", "radius", "scaling"]),
              ("MiniRocket", "minirocket", ["kernels"])]

def _lab(v):
    if isinstance(v, float) and np.isnan(v): return "none"
    try:
        f = float(v)
        if f != 0 and (abs(f) < 0.01 or abs(f) >= 1e4):
            m, e = f"{f:.0e}".split("e"); return f"{m}e{int(e)}" if m != "1" else f"1e{int(e)}"
        return f"{f:g}"
    except (TypeError, ValueError): return str(v)

def cat_sweep(ax, df, col, title, color="#2b6cb0", label=None, ylabel=True):
    d = df.copy(); d["_x"] = [_lab(v) for v in d[col]]
    s = H.summarize(d, "_x")
    def key(x):
        try: return (0, float(x))
        except ValueError: return (1 if x != "none" else 2, x)
    s = s.iloc[sorted(range(len(s)), key=lambda i: key(s["_x"].iloc[i]))]
    xs = np.arange(len(s)); labs = list(s["_x"])
    numeric = all(key(x)[0] in (0, 2) for x in labs)
    if numeric:
        ax.plot(xs, s["mean"], "o-", color=color, ms=3, lw=1.2, label=label)
        ax.fill_between(xs, s.lo, s.hi, color=color, alpha=.25)
    else:
        ax.errorbar(xs, s["mean"], yerr=[s["mean"] - s.lo, s.hi - s["mean"]], fmt="o", color=color, ms=3.5, capsize=3)
        ax.set_xlim(-0.6, len(xs) - 0.4)
    long_ = sum(len(x) for x in labs) > 10
    shown = [l if (not numeric or len(labs) <= 5 or i % 2 == 0 or i == len(labs) - 1 and len(labs) % 2 == 1) else "" for i, l in enumerate(labs)]
    long_ = sum(len(x) for x in shown) > 12
    ax.set_xticks(xs); ax.set_xticklabels(shown, rotation=35 if long_ else 0, ha="right" if long_ else "center")
    ax.set_title(title, fontsize=8); ax.grid(alpha=.3)
    if ylabel: ax.set_ylabel("Val. macro-F1")

def all_sweeps(spec, ncol, fname, extra=None):
    n = sum(len(p) for _, _, p in spec) + (1 if extra else 0)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.5 * nrow))
    axes = axes.ravel(); i = 0
    for name, csv, params in spec:
        df = pd.read_csv(f"{R}/{csv}.csv")
        for p in params:
            cat_sweep(axes[i], df[df.p_swept == p], f"p_{p}", f"{name}: {PRETTY.get(p, p)}", ylabel=(i % ncol == 0)); i += 1
    if extra: extra(axes[i]); i += 1
    for ax in axes[i:]: ax.axis("off")
    plt.tight_layout(h_pad=0.8, w_pad=0.6); plt.savefig(f"{FIG}/{fname}.pdf"); plt.show()

def dimred_panel(ax):
    d = pd.read_csv(f"{R}/dimred.csv")
    for (meth, clf), c in zip([("pca", "knn"), ("pca", "svm"), ("pca", "mlp"), ("lda", "knn"), ("lda", "svm"), ("lda", "mlp")],
                              ["#90cdf4", "#4299e1", "#2c5282", "#fbd38d", "#ed8936", "#9c4221"]):
        s = H.summarize(d[(d.p_method == meth) & (d.p_clf == clf)], "p_n").sort_values("p_n")
        ax.plot(s.p_n, s["mean"], "o-", ms=2.5, lw=1, color=c, label=f"{meth.upper()}+{clf.upper() if clf != 'mlp' else 'MLP'}")
        ax.fill_between(s.p_n, s.lo, s.hi, color=c, alpha=.2)
    ax.set_xscale("log"); ax.set_xlabel("Number of components (log scale)"); ax.set_ylabel("Validation macro-F1"); ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=2, loc="lower right")

all_sweeps(SWEEPS_FEAT, 5, "figA_sweeps_features")
fig, ax = plt.subplots(figsize=(3.5, 2.5)); dimred_panel(ax); plt.savefig(f"{FIG}/figA_dimred.pdf"); plt.show()
all_sweeps(SWEEPS_RAW, 5, "figA_sweeps_raw")

# %% [markdown]
# ## 5. Export the app model
# A small CNN on the 6 signals a phone browser provides (total acceleration and
# gyroscope), trained with rotation augmentation so the phone's exact orientation in a
# pocket matters less. Its weights go into `docs/model/cnn6.json`; 20 test windows and
# their Keras probabilities go into `check.json` so the JavaScript version can be verified.

# %%
R6 = H.load_raw(channels=6)
cnn_best = best["1-D CNN"]
app_p = {"filters": min(int(cnn_best["filters"]), 32), "kernel": int(cnn_best["kernel"]), "layers": int(cnn_best["layers"]), "dropout": cnn_best["dropout"]}
aug_src = open("04_extras.py").read()
exec(aug_src[aug_src.index("def rot_matrix"):aug_src.index("cnn_df = pd.read_csv")])
app_rows = []
for seed in range(5):
    keras.utils.set_random_seed(seed)
    rng = np.random.RandomState(seed)
    tr, es = H.subject_folds(R6["s_train"], 7, seed)[0]
    Xa = np.concatenate([R6["X_train"][tr], rotate(R6["X_train"][tr], rng)]); ya = np.concatenate([yf[tr], yf[tr]])
    mu, sd = Xa.mean(axis=(0, 1)), Xa.std(axis=(0, 1)) + 1e-8
    m6 = build_seq("1-D CNN", app_p, seed, n_ch=6)
    m6.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    m6.fit((Xa - mu) / sd, ya, validation_data=((R6["X_train"][es] - mu) / sd, yf[es]), epochs=40, batch_size=64, verbose=0,
           callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    pr = m6.predict((R6["X_test"] - mu) / sd, verbose=0)
    prr = m6.predict((rotate(R6["X_test"], np.random.RandomState(99)) - mu) / sd, verbose=0)
    app_rows.append({"seed": seed, "test_f1": f1_score(yt, pr.argmax(1), average="macro"),
                     "test_f1_rotated": f1_score(yt, prr.argmax(1), average="macro"), "params": m6.count_params()})
    if seed == 0: app_model, app_mu, app_sd = m6, mu, sd
APP = pd.DataFrame(app_rows); APP.to_csv(f"{R}/app_model_test.csv", index=False)
print(APP.round(4)); print(APP[["test_f1", "test_f1_rotated"]].agg(["mean", "std"]).round(4))

layers_json = []
for L in app_model.layers:
    if isinstance(L, layers.Conv1D):
        k, b = L.get_weights(); layers_json.append({"type": "conv1d", "k": k.shape[0], "cin": k.shape[1], "cout": k.shape[2],
                                                    "kernel": np.round(k.ravel(), 6).tolist(), "bias": np.round(b, 6).tolist()})
    elif isinstance(L, layers.MaxPooling1D): layers_json.append({"type": "maxpool", "size": 2})
    elif isinstance(L, layers.GlobalAveragePooling1D): layers_json.append({"type": "gap"})
    elif isinstance(L, layers.Dense):
        k, b = L.get_weights(); layers_json.append({"type": "dense", "cin": k.shape[0], "cout": k.shape[1],
                                                   "kernel": np.round(k.ravel(), 6).tolist(), "bias": np.round(b, 6).tolist()})
os.makedirs(f"{DOCS}/model", exist_ok=True); os.makedirs(f"{DOCS}/samples", exist_ok=True); os.makedirs(f"{DOCS}/results", exist_ok=True)
desc = f"a 1-D CNN with {app_p['layers']} convolutional layers of {app_p['filters']} filters (width {app_p['kernel']}), {app_model.count_params():,} weights in total, trained with rotation augmentation"
json.dump({"classes": H.CLASSES, "mean": app_mu.tolist(), "std": app_sd.tolist(), "layers": layers_json, "description": desc},
          open(f"{DOCS}/model/cnn6.json", "w"))
rng = np.random.RandomState(1); idx = rng.choice(len(yt), 20, replace=False)
probs = app_model.predict((R6["X_test"][idx] - app_mu) / app_sd, verbose=0)
json.dump({"windows": np.round(R6["X_test"][idx], 6).tolist(), "probs": probs.tolist()}, open(f"{DOCS}/model/check.json", "w"))
samples = []
for c in range(6):
    i = np.where(yt == c)[0][40]
    samples.append({"label": H.CLASSES[c], "person": int(st[i]), "window": np.round(R6["X_test"][i], 5).tolist()})
json.dump(samples, open(f"{DOCS}/samples/samples.json", "w"))
summary = {"methods": [{"name": disp(r.method), "family": r.family, "mean": round(r.test_f1, 4), "lo": round(r.lo, 4), "hi": round(r.hi, 4)}
                       for r in SUM[SUM.method != "Majority class"].itertuples()],
           "app": f"macro-F1 {APP.test_f1.mean():.3f} on the 9 test people (mean of 5 training runs); {APP.test_f1_rotated.mean():.3f} when the test phones are randomly rotated"}
json.dump(summary, open(f"{DOCS}/results/summary.json", "w"), indent=1)
print(desc); print(os.path.getsize(f"{DOCS}/model/cnn6.json") / 1024, "KB")
