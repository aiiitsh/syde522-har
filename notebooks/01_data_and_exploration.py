# %% [markdown]
# # SYDE 522 Final Project, Notebook 01: Data and exploration
# **Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca)
#
# **What's going on:** we load the UCI HAR dataset in both forms (561 features and
# raw 128 x 9 signals), check the class balance and the people in each split, look at
# a few raw windows, and use two unsupervised methods from the course (t-SNE and
# k-means) to see whether the six activities form natural groups.

# %%
import os, sys
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import har_utils as H
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.bbox": "tight"})
FIG = "../figures"; os.makedirs(FIG, exist_ok=True)
COLORS = ["#2b6cb0", "#38a169", "#d69e2e", "#805ad5", "#dd6b20", "#e53e3e"]

F = H.load_features(); R = H.load_raw()
print("features:", F["X_train"].shape, F["X_test"].shape, " raw:", R["X_train"].shape, R["X_test"].shape)
print("training people:", sorted(set(F["s_train"])))
print("test people:    ", sorted(set(F["s_test"])))
counts = pd.DataFrame({"train": np.bincount(F["y_train"]), "test": np.bincount(F["y_test"])}, index=H.CLASSES)
counts["share_%"] = (100 * (counts.train + counts.test) / (counts.train.sum() + counts.test.sum())).round(1)
print(counts)
print("windows per person: min", pd.Series(F["s_train"]).value_counts().min(), "max", pd.Series(F["s_train"]).value_counts().max())

# %% [markdown]
# ## Raw signal examples (paper appendix)

# %%
fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.2), sharex=True, sharey=True)
t = np.arange(128) / 50
for c, ax in enumerate(axes.ravel()):
    i = np.where(R["y_train"] == c)[0][10]
    for k, name in enumerate("xyz"):
        ax.plot(t, R["X_train"][i, :, 6 + k], lw=1, label=f"total acc {name}")
    ax.set_title(H.CLASSES[c]); ax.grid(alpha=.3)
for ax in axes[1]: ax.set_xlabel("Time (s)")
for ax in axes[:, 0]: ax.set_ylabel("Acceleration (g)")
axes[0, 0].legend(loc="lower left", fontsize=7)
plt.savefig(f"{FIG}/fig_raw_examples.pdf"); plt.show()

# %% [markdown]
# ## t-SNE of the 561 features (paper appendix)
# Points close together in the map are similar windows. Run on a random sample of
# 3,000 training windows to keep it fast.

# %%
rng = np.random.RandomState(0); idx = rng.choice(len(F["y_train"]), 3000, replace=False)
Z = StandardScaler().fit_transform(F["X_train"])[idx]
emb = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(Z)
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for c in range(6):
    m = F["y_train"][idx] == c
    ax.scatter(emb[m, 0], emb[m, 1], s=3, color=COLORS[c], label=H.CLASSES[c])
ax.set_xlabel("t-SNE dimension 1"); ax.set_ylabel("t-SNE dimension 2")
ax.legend(markerscale=4, fontsize=7, loc="best"); ax.set_xticks([]); ax.set_yticks([])
plt.savefig(f"{FIG}/fig_tsne.pdf"); plt.show()

# %% [markdown]
# ## k-means clustering (Lecture 7)
# Elbow plot for k = 2..10, then compare the k = 6 clusters with the true labels.

# %%
Zall = StandardScaler().fit_transform(F["X_train"])
inertia, ari = [], []
for k in range(2, 11):
    km = KMeans(k, n_init=10, random_state=0).fit(Zall)
    inertia.append(km.inertia_); ari.append(adjusted_rand_score(F["y_train"], km.labels_))
print("adjusted Rand index by k:", dict(zip(range(2, 11), np.round(ari, 3))))
km6 = KMeans(6, n_init=10, random_state=0).fit(Zall)
print(pd.crosstab(pd.Series(F["y_train"]).map(dict(enumerate(H.CLASSES))), km6.labels_, rownames=["true"], colnames=["cluster"]))
km2 = KMeans(2, n_init=10, random_state=0).fit(Zall)
moving = F["y_train"] < 3
print("k=2 agreement with moving vs still:", max(np.mean(km2.labels_ == moving), np.mean(km2.labels_ != moving)).round(3))
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.plot(range(2, 11), inertia, "o-"); ax.set_xlabel("Number of clusters k"); ax.set_ylabel("Within-cluster sum of squares"); ax.grid(alpha=.3)
plt.savefig(f"{FIG}/fig_kmeans_elbow.pdf"); plt.show()
