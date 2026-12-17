# Paper

* `overleaf/`: the paper exactly as compiled on Overleaf (IEEE conference template, `IEEEtran`): `main.tex`, `refs.bib`, `figures/`.
* `overleaf_project.zip`: the same folder as one zip, which Overleaf can open directly.
* `latex/`: the working source. `make_numbers.py` and `make_tables.py` read `results/` and write every
  number and Table II, and `flatten.py` writes the self-contained `overleaf/main.tex`.
