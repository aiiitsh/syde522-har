# SYDE 522 Final Project: submission package

**Ahmed Hesham Desoky** (ahdesoky@uwaterloo.ca), University of Waterloo, Fall 2026.
Title: *Hand-Engineered or Learned Features? Recognising the Activities of New People from Smartphone Sensors with 17 Methods*

| File | What it is |
| --- | --- |
| `SYDE522_Final_Project_Paper_Ahmed_Hesham_Desoky.pdf` | The final paper, compiled on Overleaf from the IEEE conference template: 6-page body, then references and appendix |
| `SYDE522_Final_Project_Notebooks_Ahmed_Hesham_Desoky.pdf` | All five notebooks with their outputs (the code behind every number in the paper) |
| `SYDE522_Bonus_ActivityLens_App_Ahmed_Hesham_Desoky.pdf` | Bonus: screenshots of every feature of the ActivityLens web app and how each was built and checked |
| `SYDE522_Final_Project_Video_Ahmed_Hesham_Desoky.mp4` | Bonus: 51 s video in 1080p with my voice-over, first-person subtitles and an original piano track (problem, fair testing, results, phone rotation, the app) |
| `SYDE522_Final_Project_Video_Ahmed_Hesham_Desoky.srt` | Subtitles for the video as a separate file |

**Links**

* Live app: https://aiiitsh.github.io/syde522-har/
* Code, notebooks, raw results: https://github.com/aiiitsh/syde522-har

**How the course requirements are met**

| Requirement | Where |
| --- | --- |
| At least 3 algorithms from the course | 14 course methods, 2 baselines and MiniRocket as an extra (paper Section II, Table I, with the reason for each choice) |
| Vary at least 3 parameters per algorithm | One-at-a-time sweeps of 3 or more hyperparameters per method (Section III-B, Figs. 2 and 3; all 41 sweeps in Appendix B) |
| At least 5 trials, error bars | 5 to 35 trials per setting; 95% bootstrap confidence intervals everywhere (Figs. 1 and 2) |
| Train / validation / test split | Grouped cross-validation over the 21 training people for tuning, separate early-stopping people for networks, 9 test people used once (Section I-B) |
| 3+ related-work references + dataset reference | Section I and the reference list |
| Cite any LLM use | AI-use statement in the appendix and in the reference list |
| Due date | December 20, 2026 |
