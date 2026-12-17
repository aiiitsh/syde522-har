"""numbers.tex: every number in the paper's text that comes from the result files."""
import sys, pandas as pd, numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/har/repo/results"
sys.path.insert(0, "/tmp/har/repo"); import har_utils as H
S = pd.read_csv(f"{R}/summary.csv"); PP = pd.read_csv(f"{R}/per_person.csv")
A = pd.read_csv(f"{R}/augmentation.csv"); APP = pd.read_csv(f"{R}/app_model_test.csv")
m = {}
top = S.iloc[0]; m["TopFone"] = f"{top.test_f1:.3f}"; m["TopCI"] = f"{top.lo:.3f}--{top.hi:.3f}"
pv = []
for other in S.method.iloc[1:4]:
    a = PP[PP.method == top.method].sort_values("person").f1.values; b = PP[PP.method == other].sort_values("person").f1.values
    pv.append(stats.wilcoxon(a, b).pvalue)
import math; m["WilcoxP"] = f"{math.floor(min(pv) * 100) / 100:.2f}"
nn = S[S.method.isin(["1-D CNN", "LSTM", "Simple RNN", "Echo-state reservoir"])]
m["NNtestRange"] = f"{nn.test_f1.min():.3f}--{nn.test_f1.max():.3f}"
ag = A.groupby(["aug", "test"]).macro_f1.mean()
m["AugNoneNormal"] = f"{ag['none','normal']:.3f}"; m["AugNoneRot"] = f"{ag['none','rotated']:.3f}"
m["AugRotRot"] = f"{ag['rotation','rotated']:.3f}"; m["AugRotNormal"] = f"{ag['rotation','normal']:.3f}"
m["AppFone"] = f"{APP.test_f1.mean():.3f} $\\pm$ {APP.test_f1.std():.3f}"; m["AppFoneRot"] = f"{APP.test_f1_rotated.mean():.3f}"
with open("numbers.tex", "w") as f:
    for k, v in m.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    f.write("\\input{text.tex}\n")
for k, v in m.items(): print(k, v)
for o, p in zip(S.method.iloc[1:4], pv): print("wilcoxon people", top.method, "vs", o, round(p, 4))
