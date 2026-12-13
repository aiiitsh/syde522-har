# %% [markdown]
# # SYDE 522 Final Project, Notebook 02: Feature-based models
# **Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca)
#
# **What's going on:** every classifier from the course that works on a fixed-length
# feature vector is trained on the 561 engineered features. For each one we vary at
# least three parameters, one at a time around a sensible default. Every setting is
# scored with 7-fold grouped cross-validation (3 whole people held out per fold),
# repeated with 5 seeds (35 trials) for fast models and 2 seeds (14 trials) for slow ones. The test people are never touched here.

# %%
import os, sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import har_utils as H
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

D = H.load_features()
X, y, g = D["X_train"], D["y_train"], D["s_train"]
R = "../results"; os.makedirs(R, exist_ok=True)
SEEDS, JOBS = range(5), 4
SLOW = range(2)   # slower models: 7 folds x 2 seeds = 14 trials per setting
print(X.shape, np.bincount(y))

def sweep(name, make, defaults, grid, seeds=SEEDS):
    settings = H.one_at_a_time(defaults, grid)
    df = H.run_sweep(make, settings, X, y, g, f"{R}/{name}.csv", seeds=seeds, n_jobs=JOBS, tag=name)
    for p in grid:
        s = H.summarize(df[df.p_swept == p], f"p_{p}")
        print(f"{name} | {p}:", ", ".join(f"{a}: {m:.3f} [{lo:.3f}, {hi:.3f}]" for a, m, lo, hi in s[[f'p_{p}','mean','lo','hi']].values))
    return df

# %% [markdown]
# ## Baselines: majority class and nearest centroid
# These show what "no skill" and "distance to the class mean" (Lecture 7) achieve.

# %%
base = H.run_sweep(lambda p, s: DummyClassifier(strategy="most_frequent") if p["model"] == "majority"
                   else make_pipeline(StandardScaler(), NearestCentroid()),
                   [{"model": "majority"}, {"model": "nearest_centroid"}], X, y, g,
                   f"{R}/baselines.csv", seeds=SEEDS, n_jobs=JOBS, tag="baselines")
print(H.summarize(base, "p_model"))

# %% [markdown]
# ## Perceptron (Lecture 1)
# Vary the learning rate, the number of passes through the data, and the L2 penalty.

# %%
perc = sweep("perceptron",
    lambda p, s: make_pipeline(StandardScaler(), Perceptron(eta0=p["eta0"], max_iter=p["max_iter"], alpha=p["alpha"],
                                                            penalty="l2", tol=None, random_state=s)),
    {"eta0": 0.1, "max_iter": 20, "alpha": 1e-4},
    {"eta0": [1e-4, 1e-3, 1e-2, 0.1, 1.0], "max_iter": [1, 5, 20, 50, 100], "alpha": [0.0, 1e-5, 1e-4, 1e-3, 1e-2]})

# %% [markdown]
# ## Ridge regression classifier (Lecture 2)
# Linear regression onto targets of +1/-1 per class, with an L2 penalty lambda.
# Polynomial features (degree 2) are added on top of a PCA projection, since
# degree 2 on all 561 features would give 158,000 features.

# %%
def make_ridge(p, s):
    steps = [StandardScaler()]
    if p["pca"] != 561 or p["degree"] > 1:
        steps.append(PCA(n_components=min(p["pca"], 50) if p["degree"] > 1 else p["pca"], random_state=s))
    if p["degree"] > 1:
        steps += [PolynomialFeatures(p["degree"], include_bias=False), StandardScaler()]
    return make_pipeline(*steps, RidgeClassifier(alpha=p["alpha"]))
ridge = sweep("ridge", make_ridge, {"alpha": 1.0, "degree": 1, "pca": 561},
    {"alpha": [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0], "degree": [1, 2], "pca": [10, 20, 50, 100, 200, 561]})

# %% [markdown]
# ## k-nearest neighbours (Lectures 1 and 7)
# Mahalanobis distance is done by whitening with PCA (Lecture 7: it rescales every
# direction by its spread) and then using Euclidean distance.

# %%
def make_knn(p, s):
    if p["metric"] == "mahalanobis":
        return make_pipeline(StandardScaler(), PCA(n_components=100, whiten=True, random_state=s),
                             KNeighborsClassifier(p["k"], weights=p["weights"]))
    return make_pipeline(StandardScaler(), KNeighborsClassifier(p["k"], metric=p["metric"], weights=p["weights"]))
knn = sweep("knn", make_knn, {"k": 5, "metric": "euclidean", "weights": "uniform"},
    {"k": [1, 3, 5, 9, 15, 25, 51], "metric": ["euclidean", "manhattan", "mahalanobis"], "weights": ["uniform", "distance"]})

# %% [markdown]
# ## Linear SVM (Lecture 4)
# A linear SVM has one main parameter, C (the cost of points inside the margin).

# %%
lsvm = sweep("linear_svm", lambda p, s: make_pipeline(StandardScaler(), LinearSVC(C=p["C"], dual=False, max_iter=2000, random_state=s)),
    {"C": 1.0}, {"C": [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]}, seeds=SLOW)

# %% [markdown]
# ## Kernel SVM (Lectures 5 and 6)
# Vary C, the RBF width gamma, and the kernel itself.

# %%
def make_svm(p, s):
    return make_pipeline(StandardScaler(), SVC(C=p["C"], gamma=p["gamma"], kernel=p["kernel"], degree=3))
svm = sweep("rbf_svm", make_svm, {"C": 10.0, "gamma": "scale", "kernel": "rbf"},
    {"C": [0.1, 1.0, 10.0, 100.0, 1000.0], "gamma": [1e-4, 1e-3, 1e-2, 0.1, "scale"], "kernel": ["linear", "poly", "rbf"]}, seeds=SLOW)

# %% [markdown]
# ### C x gamma heatmap (7 folds x 2 seeds)

# %%
heat = [{"C": c, "gamma": gm, "kernel": "rbf", "swept": "grid"} for c in [0.1, 1.0, 10.0, 100.0, 1000.0]
        for gm in [1e-4, 1e-3, 1e-2, 0.1, 1.0]]
svm_grid = H.run_sweep(make_svm, heat, X, y, g, f"{R}/rbf_svm_grid.csv", seeds=range(2), n_jobs=JOBS, tag="rbf_svm_grid")
print(svm_grid.groupby(["p_C", "p_gamma"]).macro_f1.mean().unstack().round(3))

# %% [markdown]
# ## Multi-layer perceptron trained with backprop (Lectures 8 and 9)
# Adam optimiser and early stopping on a held-out 10% of the training fold, as the
# course recommends, so batch size and epochs are not tuned.

# %%
def make_mlp(p, s):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(p["units"],) * p["layers"], alpha=p["alpha"],
                         learning_rate_init=p["lr"], early_stopping=True, max_iter=200, random_state=s))
mlp = sweep("mlp", make_mlp, {"units": 128, "layers": 1, "alpha": 1e-4, "lr": 1e-3},
    {"units": [16, 32, 64, 128, 256, 512], "layers": [1, 2, 3], "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], "lr": [1e-4, 1e-3, 1e-2]}, seeds=SLOW)

# %% [markdown]
# ## Decision tree, random forest and gradient boosting (extra topics)

# %%
tree = sweep("tree", lambda p, s: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_leaf"],
                                                        criterion=p["criterion"], random_state=s),
    {"max_depth": 10, "min_leaf": 1, "criterion": "gini"},
    {"max_depth": [2, 4, 6, 10, 15, None], "min_leaf": [1, 5, 20], "criterion": ["gini", "entropy"]}, seeds=SLOW)
forest = sweep("forest", lambda p, s: RandomForestClassifier(n_estimators=p["n_trees"], max_depth=p["max_depth"],
                                                            max_features=p["max_features"], n_jobs=1, random_state=s),
    {"n_trees": 100, "max_depth": None, "max_features": "sqrt"},
    {"n_trees": [10, 50, 100, 300], "max_depth": [5, 10, 20, None], "max_features": ["sqrt", "log2", 0.3]}, seeds=SLOW)
boost = sweep("boosting", lambda p, s: HistGradientBoostingClassifier(learning_rate=p["lr"], max_depth=p["max_depth"],
                                                                     max_iter=p["n_iter"], random_state=s),
    {"lr": 0.1, "max_depth": None, "n_iter": 100},
    {"lr": [0.01, 0.05, 0.1, 0.3], "max_depth": [2, 4, None], "n_iter": [50, 100, 300]}, seeds=SLOW)

# %% [markdown]
# ## Dimensionality reduction in front of k-NN, RBF SVM and MLP (extra topics)
# PCA keeps the directions with the most variance (unsupervised); LDA keeps the
# directions that best separate the classes (supervised, at most 5 for 6 classes).

# %%
def make_dr(p, s):
    dr = PCA(n_components=p["n"], random_state=s) if p["method"] == "pca" else LinearDiscriminantAnalysis(n_components=p["n"])
    clf = {"knn": KNeighborsClassifier(5), "svm": SVC(C=10.0, gamma="scale"),
           "mlp": MLPClassifier((128,), early_stopping=True, max_iter=200, random_state=s)}[p["clf"]]
    return make_pipeline(StandardScaler(), dr, clf)
dr_settings = [{"method": "pca", "n": n, "clf": c} for c in ["knn", "svm", "mlp"] for n in [5, 10, 20, 50, 100, 200]] + \
              [{"method": "lda", "n": n, "clf": c} for c in ["knn", "svm", "mlp"] for n in [1, 2, 3, 4, 5]]
dr = H.run_sweep(make_dr, dr_settings, X, y, g, f"{R}/dimred.csv", seeds=range(1), n_jobs=JOBS, tag="dimred")
print(H.summarize(dr, ["p_method", "p_clf", "p_n"]).round(3).to_string())
