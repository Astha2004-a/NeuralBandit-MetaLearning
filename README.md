# Regime Inference for Non-Stationary Neural Contextual Bandits
**Reproduction and extension of "A Neural Networks Committee for the Contextual Bandit Problem" (NeuralBandit; Allesiardo, Féraud, Bouneffouf, 2014)**

COMS W4726 Deep Learning for Data Science, Columbia University 

---

## 1. What this project does

1. **Reproduces** NeuralBandit1/2/3 on UCI Covertype (94 binary features, 7 actions) under stationary and cyclic-label-shift (non-stationary) rewards.
2. **Identifies a gap:** NeuralBandit adapts to drift only through continuous online gradient updates and EXP3 model selection, so recovery after a reward change is slow (hundreds of thousands of steps at the paper's scale).
3. **Proposes RegimeLibrary**, an online method that keeps a belief over *reward regimes* (class → action mappings). It learns the mappings from bandit feedback, spawns a new regime when none fits, and remembers old ones. It sits on top of a frozen encoder that is pretrained from bandit feedback only (no class labels).
4. **Evaluates** it against classical, neural and encoder-matched baselines under cyclic, random-permutation, recurring and partial-swap drift, with paired statistics, ablations and sensitivity analyses.
5. **Tests a learned alternative:** a recurrent (LSTM, RL²-style) meta-learner trained with a reward-only objective, to see whether adaptation can be *learned* instead of designed.

## 2. Repository layout

| File | Contents | Where to start |
|---|---|---|
| `01_NeuralBandit_Reproduction.ipynb` | Reproduction of NB1/NB2/NB3 at 2.5M steps (sections 1–10), followed by the earlier Version 1 (Reptile meta-learning, drift detection) and Version 2 (cyclic regime-aware) development history | Sections 1–10 are the reproduction. Later sections document how the project evolved |
| `02_RegimeLibrary.ipynb` | **Main extension.** Environments, baselines, encoder, RegimeKnown / RegimeLibrary, hyper-parameter selection, main comparison, statistics, ablations, sensitivity, Digits generalisation, LaTeX tables | Run top to bottom |
| `03_Recurrent_MetaLearning.ipynb` | Reward-only LSTM meta-learning experiment (curriculum and robust variants) | Optional experiment |
| `requirements.txt` | Python dependencies | |

## 3. Running the notebooks

The notebooks were developed and run in **Google Colab** with Google Drive mounted. They cache results to Drive so a disconnect does not lose work.

1. Open a notebook in Colab, mount Drive when prompted, and run all cells in order.
2. Dependencies install in the first cell of notebook 01 (`%pip install ...`); for notebooks 02 and 03 install `requirements.txt` first.
3. Covertype downloads automatically (`ucimlrepo`, falling back to scikit-learn). If neither is reachable, notebook 02 falls back to a **synthetic stand-in and prints a warning — do not report numbers from that fallback.**

Run modes and approximate cost (measured on Colab; your hardware may differ):

| Notebook | Setting | What it does | Approx. time |
|---|---|---|---|
| 01 | `RUN_TRAINING = False` (default) | Loads cached results from Drive; no training | minutes |
| 01 | `RUN_TRAINING = True` | Re-runs the 2.5M-step experiments | many hours |
| 02 | `MODE = "FAST"` | Smoke test | minutes |
| 02 | `MODE = "PAPER_LITE"` (used for reported results) | 10 seeds, 30,000 steps per run | several hours (the main comparison alone took about 80 minutes) |
| 03 | default config | encoder + curriculum + robust training and evaluation (checkpointed, resumable) | not timed; set aside a few hours on a GPU runtime |

Notebook 01 is configured to read saved results (`RUN_TRAINING = False`), so it cannot be re-executed from scratch without setting `RUN_TRAINING = True`.

## 4. Key results

All numbers below are from the saved outputs of the notebooks. **Accuracies are not comparable across notebooks** because the notebooks use different pretrained encoders (see Section 5).

### 4.1 Reproduction (notebook 01, 1 seed, 2.5M steps)

| | NB1 | NB2 | NB3 |
|---|---|---|---|
| Stationary accuracy (%) | 75.612 | **78.762** | 77.516 |
| Non-stationary accuracy (%) | 61.710 | 69.388 | **71.124** |

The reproduction is *qualitative*: NB2 is strongest when stationary and NB3 is most robust under drift, matching the paper's conclusions. It is not an exact numerical replication (one seed instead of ten, implementation differences, approximate reference regret).

### 4.2 RegimeLibrary (notebook 02, Covertype, 10 seeds, 30,000 steps, drift every 6,000)

Accuracy (%), mean ± std over seeds. Encoder test accuracy is 76.7%, which is the ceiling for every encoder-based agent.

| Agent | stationary | cyclic abrupt | random abrupt | random recurring | partial swap | mean |
|---|---|---|---|---|---|---|
| NeuralBandit3 | 57.1 | 40.3 | 43.2 | 45.8 | 48.5 | 47.0 |
| D-LinUCB | 64.4 | 61.0 | 60.5 | 60.7 | 63.0 | 61.9 |
| PreNB-Full (encoder-matched control) | 71.1 | 66.9 | 64.8 | 65.6 | 67.3 | 67.1 |
| RegimeKnown (assumes cyclic shifts) | 74.8 | 74.7 | 45.8 | 53.7 | 50.3 | 59.9 |
| **RegimeLibrary** | **74.8** | 72.1 | **69.8** | **71.2** | 67.1 | **71.0** |

* RegimeLibrary improves on the encoder-matched PreNB-Full by about **3.9 points on average** (about 5 points under cyclic and random drift, none under partial swap), and on D-LinUCB by about 9 points.
* It does not need to know the drift family: RegimeKnown, which assumes cyclic shifts, collapses under random permutations (45.8%), while RegimeLibrary holds 69.8%.
* On Digits (K = 10) RegimeLibrary averages 93.7% over four streams.
* Ablations show that the new-regime slot and posterior sharpening matter. Adaptive exploration and library memory show no measurable benefit in these experiments.
* **Statistics:** paired-bootstrap 95% confidence intervals exclude zero against most baselines, but after Holm correction over all 45 comparisons (10 seeds) none is significant at 5%, because the smallest attainable p-value with 10 seeds is already above 0.05 after that correction. Against RegimeKnown (a separate family of 5 tests), RegimeLibrary is significantly better under random abrupt, random recurring and partial-swap drift after Holm correction, and significantly worse under cyclic abrupt drift (about 2.6 points).

### 4.3 Reward-only recurrent meta-learning (notebook 03, held-out test, 10 seeds)

| Stream | Curriculum | Robust |
|---|---|---|
| stationary | 84.56 | 84.80 |
| cyclic abrupt | 73.64 | 77.75 |
| cyclic gradual | 67.82 | 71.27 |
| cyclic recurring | 81.82 | 84.10 |
| partial swap | 70.96 | 65.36 |
| random abrupt | 55.23 | 55.26 |
| random gradual | 53.24 | 53.15 |
| random recurring | 61.96 | 62.00 |
| **mean over all eight** | **68.65** | **69.21** |

The LSTM works well on cyclic drift and is weak on arbitrary random permutations (about 55%, roughly 65% of its stationary ceiling, against about 93% for RegimeLibrary). This notebook does not run baselines with its own encoder, so it shows that a reward-only recurrent policy *can* adapt, not that it beats the designed method.

## 5. Limitations and caveats

* **Encoders differ across notebooks.** Notebook 01's later phases use an encoder with 85.6% test classification accuracy; notebook 02 uses 76.7%; notebook 03 uses 84.7% (validation). Absolute accuracies must not be compared across notebooks.
* **Notebook 02's encoder training is unstable:** the best checkpoint came from epoch 1 of 15 and later epochs were worse. A later check found a learning rate (8e-4, batch 4096, 25 epochs) that gave 0.802 encoder test accuracy; the reported results do not use it.
* **Version 2 in notebook 01 (about 84% accuracy)** assumes the known family of cyclic shifts and was evaluated only on cyclic drift. The test partition had already been examined during Version 1, so those results are exploratory.
* **RegimeLibrary assumes a global class→action mapping** within each regime. It does not handle context-dependent reward changes or changes in the context distribution. Stored regimes only approximately match the true permutations (57–71% in a diagnostic run).
* **Statistical power:** with 10 seeds, Holm correction over many comparisons cannot reach 5% significance. Report confidence intervals and win counts alongside p-values.
* **Notebook 03:** training includes all eight stream types (so it is not a held-out-drift test) and uses a near-permutation (Sinkhorn) output head, so it is not "pure" meta-learning. Its "stationary + cyclic" average (79.48% for the robust model) is a post-hoc subset; the eight-stream mean is the primary result.
* Reproduction is one seed at 2.5M steps; the original paper reports ten runs.
* Hyper-parameters in notebook 02 were selected on a validation split. Part of the test split had been inspected during earlier project phases.

## 6. Requirements

Versions recorded from the final run: Python 3, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0, torch 2.14.1, tqdm 4.67.3, plus `ucimlrepo` and `joblib`. See `requirements.txt`.

## 7. Reference

R. Allesiardo, R. Féraud, D. Bouneffouf. *A Neural Networks Committee for the Contextual Bandit Problem.* ICONIP 2014.

Happy Coding!
