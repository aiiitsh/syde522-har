"""Make a clean Overleaf folder: main.tex with every macro value written in, refs.bib, figures/."""
import re, os, shutil
def macros(path):
    s = open(path).read(); out = {}; i = 0
    while True:
        j = s.find("\\newcommand{\\", i)
        if j < 0: break
        k = s.index("}", j + 12); name = s[j + 13:k]
        assert s[k + 1] == "{"; depth = 0; m = k + 1
        while True:
            if s[m] == "{": depth += 1
            elif s[m] == "}":
                depth -= 1
                if depth == 0: break
            m += 1
        out[name] = s[k + 2:m]; i = m
    return out
M = macros("numbers.tex"); T = macros("text.tex")
for k in T:  # text macros may use number macros
    for n, v in M.items(): T[k] = re.sub(r"\\" + n + r"(?![A-Za-z])", lambda _: v, T[k])
M.update(T)
src = open("main.tex").read().replace("\\input{numbers.tex}\n", "")
for _ in range(2):
    for n in sorted(M, key=len, reverse=True):
        src = re.sub(r"\\" + n + r"(?![A-Za-z])\\? ?", lambda m: M[n] + (" " if m.group(0).endswith(" ") else ""), src)
left = re.findall(r"\\(TopFone|TopCI|WilcoxP|NNtestRange|Aug\w+|App\w+|\w+Sentence|\w+Paragraph|LCsentence)\b", src)
assert not left, left
O = "/tmp/har/latex/overleaf"; shutil.rmtree(O, ignore_errors=True); os.makedirs(f"{O}/figures")
open(f"{O}/main.tex", "w").write(src); shutil.copy("refs.bib", O)
used = set(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", src))
for u in used: shutil.copy(f"figures/{u}", f"{O}/figures/{u}")
print("figures:", sorted(used))
