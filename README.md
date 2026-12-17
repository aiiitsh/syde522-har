# Smartphone Activity Recognition: 17 Methods Compared, plus ActivityLens

SYDE 522 (Fundamentals of AI) final project, University of Waterloo, Fall 2026.
Ahmed Hesham Desoky (ahdesoky@uwaterloo.ca).

**Task.** Classify 2.56-second windows of smartphone accelerometer and gyroscope data into
walking, walking upstairs, walking downstairs, sitting, standing or lying, and test the models
on people they never saw during training.

**Live app:** https://aiiitsh.github.io/syde522-har/ (open it on a phone and tap Start).

**Paper, video and bonus:** see [`submission/`](submission/) (paper PDF, notebooks PDF, bonus app report, video with subtitles). The paper's LaTeX source is in [`paper/`](paper/).

## Main result

Macro-F1 on the 9 test people no model saw during development (95% bootstrap CI over people):

| Method | Test macro-F1 |
| --- | --- |
| MiniRocket (raw signals) | 0.974 [0.949, 0.992] |
| LDA (5 dims) + MLP | 0.964 [0.939, 0.984] |
| Linear SVM | 0.963 [0.932, 0.985] |
| Ridge regression | 0.962 [0.936, 0.983] |
| RBF SVM | 0.955 [0.932, 0.974] |
| 1-D CNN (raw signals) | 0.921 [0.845, 0.974] |
| Majority class | 0.051 |

Full table in `results/summary.csv` and Fig. 1 of the paper.

## What is in this repository

| Path | Contents |
| --- | --- |
| `har_utils.py` | Shared code: data loading, grouped (by person) cross-validation, sweeps that save every trial to CSV, bootstrap confidence intervals, plotting |
| `notebooks/01_data_and_exploration` | Class balance, raw signal examples, t-SNE, k-means |
| `notebooks/02_feature_models` | Perceptron, ridge regression, k-NN, linear and RBF SVM, MLP, decision tree, random forest, gradient boosting, PCA/LDA, on the 561 engineered features |
| `notebooks/03_sequence_models` | 1-D CNN, LSTM, simple RNN and an echo-state reservoir on the raw 128 x 9 signals |
| `notebooks/04_extras` | MiniRocket, data augmentation (including phone rotation), learning curves |
| `notebooks/05_final_test_and_figures` | Picks each method's best validation setting, tests once on the 9 held-out people, makes the figures, exports the app model |
| `results/` | Every validation trial and test run as CSV |
| `figures/` | Figures used in the paper |
| `docs/` | The ActivityLens web app (served by GitHub Pages) |
| `paper/` | LaTeX source of the paper (IEEE conference template, also on Overleaf) and its build scripts |
| `submission/` | Everything handed in: paper, notebooks PDF, bonus PDF, video and subtitles |
| `screenshots/` | Screenshots of the app used in the bonus file and video |
| `tools/` | Scripts that made the screenshots, video, music and bonus PDF |

Each `.py` notebook is the same code as its `.ipynb` version (paired with jupytext).

## Protocol

* Official split: 21 training people, 9 test people. The test people are used once, at the end.
* Hyperparameters are chosen by grouped cross-validation inside the 21 training people
  (7 folds, 3 whole people held out per fold), repeated over several seeds.
* Neural networks stop training when the loss on 3 further *training* people stops improving, so the
  validation people are only used for scoring.
* At least 5 trials for every setting; results are reported with bootstrap 95% confidence intervals.

## Running it

```bash
pip install scikit-learn tensorflow sktime numba pandas matplotlib jupytext
# Download the dataset from https://archive.ics.uci.edu/dataset/240 and unzip it twice,
# so that "UCI HAR Dataset/" sits next to this README (or set HAR_DIR to its path).
cd notebooks && python 02_feature_models.py
```

Every sweep appends to its CSV and skips finished rows, so an interrupted run can simply be restarted.

## Data

D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz, "A Public Domain Dataset for Human
Activity Recognition Using Smartphones," ESANN 2013. UCI Machine Learning Repository,
doi:10.24432/C54S4K. Licensed CC BY 4.0. The dataset is not included in this repository.

## Use of AI tools

Claude (Anthropic) was used to help write code and text in this project.

## License

Code: MIT. Dataset: CC BY 4.0 (see above).
