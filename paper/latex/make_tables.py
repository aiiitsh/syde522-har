"""Write table2.tex (best setting, validation and test scores) from results/summary.csv."""
import json, pandas as pd, sys
R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/har/repo/results"
S = pd.read_csv(f"{R}/summary.csv")
DISP = {"PCA/LDA + classifier": "LDA + MLP"}
NAMES = {"kernels": "kernels", "C": "$C$", "gamma": r"$\gamma$", "alpha": r"$\alpha$", "eta0": r"$\eta$", "max_iter": "epochs",
         "n_trees": "trees", "max_depth": "depth", "max_features": "feat.", "min_leaf": "leaf", "n_iter": "iter.", "lr": "lr",
         "units": "units", "layers": "layers", "dropout": "drop", "filters": "filters", "kernel": "kernel", "step": "step",
         "size": "size", "radius": r"$\rho$", "scaling": "scale", "degree": "deg.", "pca": "PCA", "k": "$k$", "metric": "",
         "weights": "", "criterion": "", "clf": "", "method": "", "n": "dims", "model": ""}
def fmt(v):
    if v is None: return "none"
    if isinstance(v, float):
        if v != 0 and abs(v) < 0.01: return f"{v:.0e}".replace("e-0", "e-")
        return f"{v:g}"
    return str(v)
rows = []
for r in S.itertuples():
    st = json.loads(r.setting)
    if r.method in ("Majority class", "Nearest centroid"): st = {}
    parts = []
    for k, v in st.items():
        if k in ("swept", "model"): continue
        lab = NAMES.get(k, k); val = fmt(v)
        if k == "method": val = val.upper()
        if k == "clf": val = val.upper() if val != "mlp" else "MLP"
        if k == "kernel" and r.method == "RBF SVM": val = val.upper() if val == "rbf" else val
        parts.append(f"{lab}={val}" if lab else val)
    if r.method == "PCA/LDA + classifier": parts = [f"{st['method'].upper()} {st['n']} dims, then {st['clf'].upper() if st['clf'] != 'mlp' else 'MLP'}"]
    setting = ", ".join(parts).replace("_", r"\_") or "--"
    rows.append(f"{DISP.get(r.method, r.method)} & {setting} & {r.val_f1:.3f} [{r.val_lo:.3f}, {r.val_hi:.3f}] & "
                f"\\textbf{{{r.test_f1:.3f}}} [{r.lo:.3f}, {r.hi:.3f}] & {r.test_acc:.3f} & {r.fit_s:.1f} & {r.ms_per_window:.3f} \\\\")
open("table2.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
src = open("main_src.tex").read()
open("main.tex", "w").write(src.replace("\\input{table2.tex}\n", "\n".join(rows) + "\n"))
