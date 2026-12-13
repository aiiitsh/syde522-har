import sys, json, subprocess, os
sys.path.insert(0, "/tmp/har/paper")
import pandas as pd
from docx.shared import Inches, Pt
from ieee import Paper, C, L, J
REPO, OUT = "/tmp/har/repo", "/tmp/har/paper"
FIG = f"{REPO}/figures"
def png(name, dpi=300):
    out = f"{OUT}/{name}.png"
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", f"{FIG}/{name}.pdf", out[:-4]], check=True, stderr=subprocess.DEVNULL)
    return out
S = pd.read_csv(f"{REPO}/results/summary.csv")
DISP = {"PCA/LDA + classifier": "LDA (5 dims) + MLP"}
APP = pd.read_csv(f"{REPO}/results/app_model_test.csv")

P = Paper()
P.para("Hand-Engineered or Learned Features? Comparing Seventeen Methods for Recognising Activities of New People from Smartphone Sensors",
       size=22, align=C, indent=False, after=10)
for t, it in [("Ahmed Hesham Desoky", False), ("*SYDE 522: Fundamentals of AI, Fall 2026*", False), ("*University of Waterloo*", False),
              ("Waterloo, Canada", False), ("ahdesoky@uwaterloo.ca", False)]:
    P.para(t, size=11 if t.startswith("Ahmed") else 10, align=C, indent=False)
P.para("", after=8)
P.columns(2)

_ab = P.para("", size=9); _r = _ab.add_run("Abstract"); _r.bold = True; _r.italic = True; _r.font.size = Pt(9); _r.font.name = "Times New Roman"
P.runs(_ab, "—A phone that knows whether its owner is walking, climbing stairs, sitting, standing or lying down must work for people it has never seen. "
       "We ask whether classifiers built on hand-engineered features or models that learn features from raw signals generalise better to new people. "
       "Using the UCI smartphone activity dataset (30 people, 10,299 windows of 2.56 s), we compare 17 methods from a majority-class baseline to "
       "linear models, kernel SVMs, tree ensembles, multi-layer perceptrons, 1-D convolutional, recurrent and reservoir networks, and MiniRocket. "
       "Hyperparameters were chosen by cross-validation that holds out whole people, with 5 to 35 trials per setting and bootstrap confidence intervals, "
       "and each method was tested once on 9 held-out people. "
       "MiniRocket scored best (macro-F1 0.974), but simple linear models on engineered features were close behind (0.962–0.964) and train in seconds. "
       "Neural networks on raw signals looked best in validation (CNN 0.967) yet dropped to about 0.91 on the test people. "
       "Rotating the phone virtually cut a CNN's score from 0.967 to 0.584, and training with rotation augmentation restored it to 0.867. "
       "A 6,342-weight CNN now runs live in a phone browser in the public ActivityLens app. "
       "For new people, good features and simple models matter more than model depth.", 9, True, False)

P.heading("I. Introduction and Background")
P.para("In this project, I use machine learning to classify 2.56-second windows of smartphone accelerometer and gyroscope signals, recorded from a phone worn at the waist, "
       "into one of six activities: walking, walking upstairs, walking downstairs, sitting, standing, or lying down. The models are always tested on people "
       "whose data they never saw during training.")
P.para("Recognising activity from a phone underlies step and exercise tracking, inactivity alerts for older adults, rehabilitation monitoring and "
       "context-aware apps [2]. Such a system meets new users every day, so the number that matters is how well it works for a new person, not for new "
       "windows from people already seen. Errors also have unequal costs: confusing walking with walking downstairs rarely matters, but confusing lying "
       "down with sitting can hide a fall. We therefore report macro-averaged F1, which weighs all six classes equally, along with per-class recall and the "
       "score of the worst test person.")
P.para("Anguita et al. released the dataset used here and classified 561 engineered features with a multiclass SVM [1], [3]. Ronao and Cho showed that a 1-D "
       "convolutional network on raw signals matches that SVM (94.8% versus 94.6% accuracy) [4]. Hammerla et al. compared feed-forward, convolutional and "
       "LSTM networks on three wearable datasets and found that the best model depends strongly on the dataset [5]; Ordóñez and Roggen combined "
       "convolution with LSTMs [6], and Wang et al. survey deep methods for the field [2]. Most studies report one best number per model. "
       "We instead compare a wide range of methods under one subject-independent protocol with repeated trials, and ask: do hand-engineered or learned "
       "features generalise better to new people? We also deploy a model in a phone browser to see what changes outside the lab.")

P.sub("A. Dataset")
P.para("The UCI “Human Activity Recognition Using Smartphones” dataset [1], [7] (CC BY 4.0) contains 30 volunteers aged 19 to 48 who performed the six "
       "activities with a Samsung Galaxy S II on the waist. Accelerometer and gyroscope were sampled at 50 Hz and cut into 2.56 s windows (128 samples) with "
       "50% overlap, giving 10,299 windows. Classes are roughly balanced (13.7% to 18.9% each). Each window comes in two forms, and both are used. "
       "**Raw signals** form a 128 × 9 series: total acceleration and body acceleration (gravity removed by a 0.3 Hz low-pass filter) in g, and angular "
       "velocity in rad/s, along x, y and z. **Engineered features** are 561 values per window (means, deviations, energies, correlations, FFT statistics, "
       "angles to gravity), scaled to [−1, 1]. The output is one of six labels. All inputs are numeric and are standardised with training-fold statistics only.")
P.sub("B. Training, Validation and Test Data")
P.para("The official split keeps 21 people (7,352 windows) for training and 9 different people (2,947 windows) for testing. Hyperparameters were chosen by "
       "grouped cross-validation inside the 21 training people: 7 folds, each holding out 3 whole people. Splitting by person matters because overlapping "
       "windows of the same person are near-duplicates; a random split would leak them into validation. Fast models were repeated with 5 seeds that reshuffle "
       "the folds (35 trials per setting), slower ones with 2 seeds (14 trials), and neural networks with 5 trials that each hold out a different 3-person group. "
       "The best validation setting of every method was saved to a file before the test people were loaded; each was then retrained on all 21 people "
       "(5 or 10 seeds) and scored once on the test set. Confidence intervals are 95% bootstrap intervals computed with SciPy, over trials for "
       "validation and over the 9 test people for test scores.")

P.heading("II. Methods")
P.para("Table I lists the 17 methods. Each course method varied three or more parameters where it has them, one at a time around a default, and the RBF SVM "
       "also had a 5 × 5 grid over C and γ. Networks used the Adam optimiser and early stopping on validation loss (patience 5), so batch size and "
       "epochs were not tuned, as the course recommends. Beyond the lectures we added MiniRocket [8], which convolves the signals with about 10,000 fixed "
       "random kernels and trains only a ridge readout, much like a reservoir without recurrence; data augmentation including random 3-D rotation of the "
       "sensor axes [12]; and learning curves over the number of training people. Reinforcement learning was not used because the task has no actions or "
       "rewards. k-means and t-SNE were used only for analysis: k-means with k = 2 split moving from still activities with 99.7% agreement, but k = 6 matched "
       "the six labels poorly (adjusted Rand index 0.42), so the classes are not natural clusters (Appendix).")

P.columns(1)
rows = [["Method (lecture)", "Input", "Parameters varied (best value in bold in Table II)", "Fixed"],
        ["Majority class; nearest centroid (L3, L7)", "Features", "none (baselines)", "–"],
        ["Perceptron (L1)", "Features", "learning rate 1e-4–1; epochs 1–100; L2 penalty 0–1e-2", "one-vs-rest"],
        ["Ridge regression classifier (L2)", "Features", "λ 1e-3–1e3; polynomial degree 1, 2; PCA components 10–561", "targets ±1"],
        ["k-nearest neighbours (L1, L7)", "Features", "k 1–51; Euclidean, Manhattan, Mahalanobis; uniform or distance weights", "standardised"],
        ["Linear SVM (L4)", "Features", "C 1e-3–100 (its only parameter)", "squared hinge"],
        ["Kernel SVM (L5, L6)", "Features", "C 0.1–1000; γ 1e-4–1; kernel linear, cubic, RBF", "one-vs-one"],
        ["MLP, backpropagation (L8, L9)", "Features", "hidden units 16–512; layers 1–3; L2 α 1e-5–0.1; learning rate 1e-4–1e-2", "Adam, early stop"],
        ["Decision tree; random forest; gradient boosting (extra)", "Features", "depth 2–none; leaf size; criterion | trees 10–300; depth; features per split | learning rate; depth; iterations", "–"],
        ["PCA or LDA + k-NN, SVM, MLP (extra)", "Features", "PCA 5–200 or LDA 1–5 components; classifier", "fit in fold"],
        ["1-D CNN (L12)", "Raw 128×9", "filters 8–128; kernel width 3–11; conv layers 1–3; dropout 0–0.6", "Adam, early stop"],
        ["LSTM (L11)", "Raw", "units 16–128; layers 1, 2; dropout 0–0.5", "Adam, early stop"],
        ["Simple RNN (L11)", "Raw", "units 16–128; layers 1, 2; keep every 1st, 2nd, 4th sample", "Adam, early stop"],
        ["Echo-state reservoir (L11)", "Raw", "size 50–1000; spectral radius 0.5–1.2; input scaling 0.1–2", "ridge readout"],
        ["MiniRocket [8] (beyond course)", "Raw", "number of random kernels 1,000–10,000", "ridge readout"]]
P.table(rows, [Inches(2.2), Inches(0.75), Inches(3.45), Inches(0.85)], "Table I|Methods compared and the parameters varied")
P.columns(2)

P.heading("III. Results")
P.sub("A. Overall Comparison")
best = S.iloc[0]
P.para(f"Fig. 1 and Table II give the test scores. MiniRocket was best (macro-F1 {best.test_f1:.3f}, 95% interval {best.lo:.3f}–{best.hi:.3f}), followed by "
       "a cluster of simple models on the engineered features: LDA to 5 dimensions followed by an MLP (0.964), the linear SVM (0.963) and ridge regression (0.962). "
       "Across 10 seeds MiniRocket beat each of these by about 0.01, but a Wilcoxon signed-rank test gave p = 0.06, so the top four are not clearly different. "
       "Even the perceptron reached 0.948. All raw-signal neural networks scored lower on new people (0.896–0.916), with wide intervals.")
P.figure(png("fig1_comparison"), 3.35, "Fig. 1. Test macro-F1 on the 9 held-out people for every method (mean over 5–10 training seeds; bars are 95% bootstrap intervals over test people). "
         "MiniRocket and linear models on engineered features lead; raw-signal networks generalise worse. Majority class (0.05) is omitted.")
P.para("The most striking result is the gap between validation and test for neural networks on raw signals (Table II). The CNN had the second-highest "
       "validation score (0.967) but fell to 0.908 on test people, while linear models rose from about 0.945 to 0.962. Two causes are likely. First, the "
       "networks used the validation people for early stopping and for scoring, which flatters their validation score; feature models had no such step. Second, "
       "the engineered features include gravity angles that describe posture in a person-independent way, whereas networks trained on 18 people can fit "
       "person-specific movement patterns. MiniRocket, whose features are random and fixed, avoided this gap (0.977 to 0.974).")

P.columns(1)
rows = [["Method", "Best setting (validation)", "Val. F1 [95% CI]", "Test F1 [95% CI]", "Test acc.", "Fit (s)", "ms/window"]]
for r in S.itertuples():
    st = json.loads(r.setting); st = ", ".join(f"{k}={v}" for k, v in st.items() if k != "model")
    rows.append([DISP.get(r.method, r.method), st or "–", f"{r.val_f1:.3f} [{r.val_lo:.3f}, {r.val_hi:.3f}]", f"{r.test_f1:.3f} [{r.lo:.3f}, {r.hi:.3f}]",
                 f"{r.test_acc:.3f}", f"{r.fit_s:.1f}", f"{r.ms_per_window:.3f}"])
P.table(rows, [Inches(1.35), Inches(2.15), Inches(1.05), Inches(1.05), Inches(0.5), Inches(0.5), Inches(0.6)],
        "Table II|Best setting, validation and test macro-F1, accuracy and cost of every method (sorted by test F1)", size=7)
P.columns(2)

P.sub("B. Effect of Parameters")
P.para("Fig. 2 shows six representative sweeps; the rest are in the notebooks. **k-NN** improved from 0.842 at k = 1 to 0.879 at k = 15–25 as voting "
       "smoothed noisy neighbours, and Manhattan distance (0.883) beat Euclidean (0.867); whitening for a Mahalanobis distance hurt badly (0.697) because it "
       "amplifies hundreds of low-variance, noisy directions. The **linear SVM** peaked at C = 0.01–0.1 (0.942) and declined to 0.925 at C = 100: a soft margin "
       "regularises. The **MLP** was flat (0.927–0.935) across 16 to 512 units, 1 to 3 layers and every L2 penalty, which suggests the classes are nearly "
       "linearly separable in feature space. The **random forest** saturated at 50 trees and preferred log2(561) features per split (0.922 versus 0.892 for 30%). "
       "The **CNN** needed at least 16 filters (8 gave 0.943) and was insensitive to kernel width, depth and dropout. The **reservoir** improved with size "
       "(0.901 at 50 units, 0.948 at 300) but barely changed with spectral radius, even at 1.2, because each window is only 128 steps long.")
P.columns(1)
P.figure(png("fig2_sweeps"), 6.6, "Fig. 2. Validation macro-F1 against one parameter for six methods (mean with 95% bootstrap band; other parameters at their defaults). "
         "Most methods are robust over wide ranges; k-NN needs k ≥ 15, the linear SVM needs a soft margin, the CNN needs ≥ 16 filters, and the reservoir needs ≥ 300 units.")
P.columns(2)
P.para("Fig. 3 shows the RBF SVM grid. Performance was high for γ ≤ 10⁻³ and C ≥ 1, then collapsed to chance (0.05) for γ ≥ 0.1: the Gaussians "
       "become so narrow that the SVM turns into a lookup table that cannot generalise, exactly as described in Lecture 6. Other sweeps told the same story. "
       "The perceptron lost accuracy with a strong L2 penalty (0.818 at 0.01) and with a single epoch (0.893); ridge regression was stable for λ ≤ 10 but fell "
       "to 0.702 with only 10 PCA components, and polynomial features of degree 2 hurt (0.887). A depth-2 decision tree reached only 0.370, and boosting worked "
       "best with very shallow trees (depth 2, 0.937). For the simple RNN, using all 128 time steps scored 0.890 while keeping every 4th step scored 0.952: "
       "shorter sequences ease the vanishing-gradient problem. A 2-layer LSTM (0.962) beat a 1-layer one (0.947). LDA to its maximum of 5 dimensions lifted "
       "k-NN, SVM and MLP all to about 0.95, while PCA needed 200 components to reach 0.93: supervised projection keeps what separates the classes.")
P.figure(png("fig3_svm_heatmap"), 3.1, "Fig. 3. RBF SVM validation macro-F1 over cost C and width γ (7 folds × 2 seeds). Large γ turns the SVM into a lookup table and performance collapses.")

P.sub("C. Where the Errors Are")
P.para("Both the best feature model and MiniRocket make almost all their errors between sitting and standing (Fig. 4): 11% of sitting windows were called "
       "standing. A waist-worn phone barely moves in either posture, and its tilt differs only slightly. Per person, MiniRocket's macro-F1 ranged from 0.888 to "
       "0.999, the linear SVM's from 0.859 to 0.998 and the perceptron's from 0.804 to 0.993, so the average hides a much weaker result for some users.")
P.columns(1)
P.figure(png("fig4_confusion"), 5.6, "Fig. 4. Confusion matrices on the test people (% of each true class) for the best feature model and the best raw-signal model. Both confuse sitting and standing.")
P.columns(2)
P.sub("D. How Much Data Is Needed")
P.para("Fig. 5 trains four models on 3 to 18 people. MiniRocket reached 0.942 with only 3 people and the CNN 0.911, while the RBF SVM and MLP needed about 12 "
       "people to pass 0.93. With all 18 people the order was MiniRocket (0.975), CNN (0.967), RBF SVM (0.949) and MLP (0.946). Every curve was still rising "
       "slowly, so more people would help all methods.")
P.figure(png("fig5_learning_curves"), 3.1, "Fig. 5. Validation macro-F1 against the number of training people (5 trials each; bands are 95% intervals). Random-kernel features need the fewest people.")
P.sub("E. Deployment: Phone Orientation and the ActivityLens App")
P.para("Real users carry phones at different angles. When the validation people's sensor axes were randomly rotated about the vertical axis (with up to 15° "
       "tilt), a CNN trained normally dropped from 0.967 to 0.584 (Fig. 6). Jitter and scaling augmentation did not help. Training on rotated copies "
       "recovered 0.867 on rotated data at a small cost on normal data (0.944). We therefore deployed a small CNN (2 layers of 32 filters, 6,342 weights) on "
       "the six signals a browser provides (total acceleration and gyroscope), trained with rotation augmentation. It scored "
       f"{APP.test_f1.mean():.3f} ± {APP.test_f1.std():.3f} on the test people and {APP.test_f1_rotated.mean():.3f} on rotated test data (5 runs). "
       "The ActivityLens web app (https://aiiitsh.github.io/syde522-har/) runs this network in plain JavaScript on the phone, resamples the browser's "
       "motion events to 50 Hz, and updates every 1.28 s; its outputs match Keras to within 2 × 10⁻⁶. No data leaves the device.")
P.figure(png("fig7_augmentation"), 3.1, "Fig. 6. CNN validation macro-F1 with each training augmentation, tested on the normal validation people and on the same people with the phone rotated (5 trials). Only rotation augmentation survives a rotated phone.")

P.heading("IV. Discussion")
P.para("Three findings stand out. First, for recognising activities of new people, model depth did not pay: linear models on good features matched or beat "
       "every neural network and train in seconds. The perceptron, the oldest method in the course, scored 0.948. Second, validation scores can mislead when "
       "the same people serve for early stopping and evaluation, and the test set exposed this for all four raw-signal networks; holding out a separate "
       "early-stopping group, or nesting it inside each fold, is the fix. Third, MiniRocket shows that learned weights are not what makes raw-signal models "
       "work here: thousands of random, fixed convolutions with a linear readout gave the best and most stable result, echoing the reservoir and the "
       "random-feature perceptron of the lectures. Its cost is speed (49 s to train, 1.1 ms per window versus 0.006 ms for the linear SVM; Appendix Fig. A4).")
P.para("The work has limits. All data comes from one phone model at one body position and from young adults, so the scores overstate real-world accuracy; "
       "the rotation experiment and the app make this concrete. Sitting and standing remain hard for every method. Some sweeps used 7–14 rather than 35 trials, "
       "and differences of 0.01 between the top methods are within the noise.")

P.heading("V. Conclusion")
P.para("We compared 17 methods on a subject-independent smartphone activity task, varying three or more parameters for each and repeating every experiment "
       "at least five times. MiniRocket achieved the best test macro-F1 (0.974), with linear SVM, ridge regression and LDA-based models close behind (0.962–0.964), "
       "while CNN, LSTM, RNN and reservoir networks generalised less well to new people (0.896–0.916) despite high validation scores. Rotation augmentation "
       "is essential once the phone leaves the lab, and a 6,342-weight CNN now runs live in a public web app. Future work should collect data from more "
       "body positions and people, and use a separate early-stopping group for neural networks.")

P.heading("References")
refs = [
 "[1] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in *Proc. 21st European Symp. Artificial Neural Networks (ESANN)*, Bruges, Belgium, 2013.",
 "[2] J. Wang, Y. Chen, S. Hao, X. Peng, and L. Hu, “Deep learning for sensor-based activity recognition: A survey,” *Pattern Recognition Letters*, vol. 119, pp. 3–11, 2019.",
 "[3] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “Human activity recognition on smartphones using a multiclass hardware-friendly support vector machine,” in *Proc. IWAAL*, LNCS vol. 7657, 2012, pp. 216–223.",
 "[4] C. A. Ronao and S.-B. Cho, “Deep convolutional neural networks for human activity recognition with smartphone sensors,” in *Proc. ICONIP*, LNCS vol. 9492, 2015, pp. 46–53.",
 "[5] N. Y. Hammerla, S. Halloran, and T. Plötz, “Deep, convolutional, and recurrent models for human activity recognition using wearables,” in *Proc. IJCAI*, 2016, pp. 1533–1540.",
 "[6] F. J. Ordóñez and D. Roggen, “Deep convolutional and LSTM recurrent neural networks for multimodal wearable activity recognition,” *Sensors*, vol. 16, no. 1, art. 115, 2016.",
 "[7] J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, “Human Activity Recognition Using Smartphones,” UCI Machine Learning Repository, 2013, doi: 10.24432/C54S4K.",
 "[8] A. Dempster, D. F. Schmidt, and G. I. Webb, “MiniRocket: A very fast (almost) deterministic transform for time series classification,” in *Proc. 27th ACM SIGKDD*, 2021, pp. 248–257.",
 "[9] H. Jaeger, “The ‘echo state’ approach to analysing and training recurrent neural networks,” GMD Report 148, German National Research Center for Information Technology, 2001.",
 "[10] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.",
 "[11] F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.",
 "[12] T. T. Um *et al.*, “Data augmentation of wearable sensor data for Parkinson’s disease monitoring using convolutional neural networks,” in *Proc. 19th ACM ICMI*, 2017, pp. 216–220.",
 "[13] Anthropic, “Claude,” large language model, used for coding and editing assistance, accessed Dec. 2026. [Online]. Available: https://claude.ai",
]
for r in refs: P.para(r, size=8, align=L, indent=False, after=2)

# ----------------------------------------------------------------- appendix
P.page_break(1)
P.heading("Appendix")
P.para("**A. Code, data and app.** All code, every validation trial (CSV), the test runs and the figures are at https://github.com/aiiitsh/syde522-har. "
       "The ActivityLens app is at https://aiiitsh.github.io/syde522-har/. Notebooks 01–05 reproduce every number in this paper.", indent=False, after=4)
P.para("**B. Use of generative AI.** Claude (Anthropic) [13] was used to help write code, plan the experiments and edit the text. All experiments were run "
       "and all results checked by the author.", indent=False, after=6)
P.figure(png("fig_raw_examples", 200), 6.4, "Fig. A1. Example raw total-acceleration windows for each activity (one training person). Moving activities oscillate; still ones differ mainly in the gravity direction.")
P.figure(png("fig_tsne", 200), 3.2, "Fig. A2. t-SNE of the 561 engineered features (3,000 training windows). Moving and still activities separate cleanly; sitting and standing overlap.")
P.figure(png("fig_kmeans_elbow", 200), 3.2, "Fig. A3. k-means within-cluster sum of squares against k. k = 2 recovers moving versus still (99.7% agreement); k = 6 matches the labels poorly (adjusted Rand index 0.42).")
P.figure(png("fig6_cost", 200), 3.4, "Fig. A4. Test macro-F1 against prediction time per window (log scale). Linear models are both accurate and the fastest.")
shots = "/tmp/har/video/shots"
P.figure(f"{shots}/02_live_walking.png", 2.2, "Fig. A5. ActivityLens Live tab on a phone, recognising walking from replayed test-set sensor data.")
P.figure(f"{shots}/07_results.png", 5.0, "Fig. A6. ActivityLens Results & About tab: comparison chart and model card.")
P.save(f"{OUT}/SYDE522_Final_Project_Paper_Ahmed_Hesham_Desoky.docx")
print("saved")
