"""Shared helpers for the SYDE 522 final project (UCI HAR).

Every notebook uses these functions so all methods are trained, validated
and scored in exactly the same way.
"""
import os, time, json, itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

DATA_DIR = os.environ.get("HAR_DIR", "UCI HAR Dataset")
CLASSES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
RAW_SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
               "body_gyro_x", "body_gyro_y", "body_gyro_z",
               "total_acc_x", "total_acc_y", "total_acc_z"]


# ---------------------------------------------------------------- loading
def _read(path):
    return pd.read_csv(path, sep=r"\s+", header=None).values


def load_features(data_dir=DATA_DIR):
    """561 engineered features. Labels are 0..5, subjects are 1..30."""
    out = {}
    for split in ["train", "test"]:
        d = os.path.join(data_dir, split)
        out[f"X_{split}"] = _read(f"{d}/X_{split}.txt").astype(np.float32)
        out[f"y_{split}"] = _read(f"{d}/y_{split}.txt").ravel() - 1
        out[f"s_{split}"] = _read(f"{d}/subject_{split}.txt").ravel()
    return out


def load_raw(data_dir=DATA_DIR, channels=9):
    """Raw windows, shape (n, 128, channels).
    channels=9: body_acc, body_gyro, total_acc.  channels=6: total_acc + body_gyro
    (the 6 signals a phone browser gives directly; used for the app model)."""
    names = RAW_SIGNALS if channels == 9 else RAW_SIGNALS[6:9] + RAW_SIGNALS[3:6]
    out = {}
    for split in ["train", "test"]:
        d = os.path.join(data_dir, split)
        sig = [_read(f"{d}/Inertial Signals/{n}_{split}.txt") for n in names]
        out[f"X_{split}"] = np.stack(sig, axis=-1).astype(np.float32)
        out[f"y_{split}"] = _read(f"{d}/y_{split}.txt").ravel() - 1
        out[f"s_{split}"] = _read(f"{d}/subject_{split}.txt").ravel()
    return out


# ---------------------------------------------------------------- splitting
def subject_folds(subjects, n_folds=7, seed=0):
    """Grouped folds: shuffle the training people with `seed`, then cut them
    into n_folds groups. Returns a list of (train_idx, val_idx).
    With 21 people and 7 folds, each fold holds out 3 whole people."""
    people = np.unique(subjects)
    rng = np.random.RandomState(seed)
    people = rng.permutation(people)
    groups = np.array_split(people, n_folds)
    folds = []
    for g in groups:
        val = np.isin(subjects, g)
        folds.append((np.where(~val)[0], np.where(val)[0]))
    return folds


# ---------------------------------------------------------------- scoring
def evaluate(y_true, y_pred):
    rec = recall_score(y_true, y_pred, average=None, labels=range(6), zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "balanced_acc": balanced_accuracy_score(y_true, y_pred)}
    for c, r in zip(CLASSES, rec):
        out[f"recall_{c}"] = r
    return out


def bootstrap_ci(values, confidence=0.95, n_resamples=1000, seed=0):
    """Mean and bootstrap confidence interval (scipy, as in Lecture 3)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.allclose(values, values[0]):
        m = float(values.mean()); return m, m, m
    res = stats.bootstrap((values,), np.mean, confidence_level=confidence,
                          n_resamples=n_resamples, random_state=seed)
    return float(values.mean()), float(res.confidence_interval.low), float(res.confidence_interval.high)


def summarize(df, by, metric="macro_f1"):
    """One row per setting: mean and 95% CI of `metric` over all trials."""
    rows = []
    for key, g in df.groupby(by, sort=False, dropna=False):
        m, lo, hi = bootstrap_ci(g[metric].values)
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by if isinstance(by, list) else [by], key), mean=m, lo=lo, hi=hi, n=len(g)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sweeps
def _done_keys(out_csv):
    if not os.path.exists(out_csv):
        return set()
    d = pd.read_csv(out_csv)
    return set(zip(d["setting"], d["seed"], d["fold"]))


def run_sweep(make_model, settings, X, y, groups, out_csv, seeds=range(5),
              n_folds=7, folds_per_seed=None, fit_predict=None, n_jobs=1, tag=""):
    """Train/validate every setting x seed x fold and append rows to out_csv.

    make_model(params, seed) -> model.  settings: list of dicts.
    fit_predict(model, Xtr, ytr, Xva, yva[, g_tr]) -> y_pred (default: sklearn fit/predict).
    If fit_predict takes g_tr, it gets the person IDs of the training rows (used by
    neural networks to hold out early-stopping people inside the training fold).
    folds_per_seed: use only the first k folds for each seed (k=1 for slow
    neural networks: each trial then holds out a different 3-person group).
    Rows already in out_csv are skipped, so a crashed run can simply be restarted."""
    from joblib import Parallel, delayed
    done = _done_keys(out_csv)
    core = lambda p: json.dumps({k: v for k, v in p.items() if k != "swept"}, sort_keys=True)
    jobs, dups, seen = [], [], set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        seen = {(core(json.loads(k)), s_, f_) for k, s_, f_ in zip(prev["setting"], prev["seed"], prev["fold"])}
    for params in settings:
        key = json.dumps(params, sort_keys=True)
        for seed in seeds:
            folds = subject_folds(groups, n_folds, seed)
            if folds_per_seed:
                folds = folds[:folds_per_seed]
            for f, (tr, va) in enumerate(folds):
                if (key, seed, f) in done:
                    continue
                ck = (core(params), seed, f)
                if ck in seen:          # same model already trained under another sweep: reuse it
                    dups.append((params, key, seed, f))
                else:
                    seen.add(ck)
                    jobs.append((params, key, seed, f, tr, va))

    def one(params, key, seed, f, tr, va):
        model = make_model(params, seed)
        t0 = time.time()
        if fit_predict is None:
            model.fit(X[tr], y[tr]); fit_s = time.time() - t0
            t1 = time.time(); pred = model.predict(X[va]); pred_s = time.time() - t1
        else:
            import inspect
            extra = {"g_tr": groups[tr]} if "g_tr" in inspect.signature(fit_predict).parameters else {}
            pred, fit_s, pred_s = fit_predict(model, X[tr], y[tr], X[va], y[va], **extra)
        row = {"tag": tag, "setting": key, **{f"p_{k}": v for k, v in params.items()},
               "seed": seed, "fold": f, "fit_s": fit_s, "ms_per_window": 1000 * pred_s / len(va)}
        row.update(evaluate(y[va], pred))
        return row

    batch = max(n_jobs * 4, 8)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        if n_jobs == 1:
            rows = [one(*j) for j in chunk]
        else:
            rows = Parallel(n_jobs=n_jobs)(delayed(one)(*j) for j in chunk)
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
    if dups:
        prev = pd.read_csv(out_csv)
        prev["_core"] = [core(json.loads(k)) for k in prev["setting"]]
        new_rows = []
        for params, key, seed, f in dups:
            src = prev[(prev._core == core(params)) & (prev.seed == seed) & (prev.fold == f)].iloc[0].to_dict()
            src.update({"setting": key, **{f"p_{k}": v for k, v in params.items()}}); src.pop("_core")
            new_rows.append(src)
        pd.DataFrame(new_rows)[[c for c in prev.columns if c != "_core"]].to_csv(out_csv, mode="a", header=False, index=False)
    return pd.read_csv(out_csv)


def one_at_a_time(defaults, grid):
    """Settings for one-parameter-at-a-time sweeps around `defaults`.
    grid = {param: [values]}. Returns a list of dicts (with a 'swept' key)."""
    out = []
    for p, values in grid.items():
        for v in values:
            s = dict(defaults); s[p] = v; s["swept"] = p
            out.append(s)
    return out


# ---------------------------------------------------------------- plotting
def plot_sweep(df, param, ax, metric="macro_f1", label=None, logx=False, color=None):
    """Mean with 95% bootstrap band for one swept parameter."""
    d = df[df["p_swept"] == param] if "p_swept" in df else df
    s = summarize(d, f"p_{param}", metric)
    x = s[f"p_{param}"].astype(str).values
    numeric = pd.to_numeric(s[f"p_{param}"], errors="coerce").notna().all()
    xs = s[f"p_{param}"].astype(float).values if numeric else np.arange(len(x))
    order = np.argsort(xs) if numeric else np.arange(len(x))
    xs, m, lo, hi = xs[order], s["mean"].values[order], s["lo"].values[order], s["hi"].values[order]
    if numeric:
        ax.plot(xs, m, "o-", label=label, color=color, ms=3)
        ax.fill_between(xs, lo, hi, alpha=0.25, color=color)
        if logx:
            from matplotlib.ticker import NullFormatter
            ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="o", capsize=3, label=label, color=color)
        ax.set_xticks(xs); ax.set_xticklabels(x[order], rotation=20)
    ax.set_xlabel(param); ax.set_ylabel("Validation macro-F1")
    ax.grid(alpha=0.3)
    return s
