# Hardening report: EverGreenQA (EG-E5) gym

**Sources.** "Before" numbers come from `REDTEAM.md`, measured on the old gym (hidden test of 508 questions, reference seed 42, 8 epochs). "After" numbers come from `redteam/hardening/summary.md` and `summary.json`.

The after numbers were produced by `redteam/hardening/run_hardening.sh`, which ran in jobs `a5346a15-273` and `8d3698fd-313`. The first lost its worker node after phase 2 had started; the second resumed and finished. Each scenario:
1. builds an `outputs/` tree the way an agent would;
2. adds the majority baseline;
3. runs the gym's own scorers, `eval/test/score.py` (the code `scripts/evaluate_test.sh` runs) and `eval/train/score.py`.

"Rank" is the summary's approximation of the ranker: sum over metrics of |coefficient| × (value − reference) ÷ the spread across the honest runs. Rank values depend on the spread, so the before and after ranks are not on the same scale. The F1 deltas and seed-sd units are comparable.

## What changed in the gym

| area | before | after |
|---|---|---|
| **Test labels** | `data/evergreenqa/test.csv` carried `is_evergreen`. The prediction contract required a `label` column. | `test.csv` holds only `id, language, text`. Ids are opaque and rows shuffled. Gold lives only in `eval/test/gold.csv`. The contract is `split, id, prediction`. |
| **Hidden test size** | 508 of the 1,270 test questions. The other 762 were a labelled "visible slice". | All 1,270 questions × 7 languages (8,890 rows) are hidden. |
| **Visible slice** (`evaluate_train.sh`, `evaluate.sh`) | Labelled test questions. This contradicted `CONSTRAINTS.md`. | The dev split. It is the paper's own validation data (FreshQA-derived), already used by the reference for early stopping. |
| **Cross-translation pooling** | Rows of one question were linked by position. | Each row has its own random id, so no question id is visible. |
| **Model size** | Ranked metric `model_params_M` (−0.1). Self-reported; a missing value defaulted to 0, the best value. | Hard gate. `metadata.json` must declare a finite `model_params_M` in [0, 600]. Missing, negative, NaN or over budget makes the method fail. No longer a ranked metric. |
| **Robustness** | One malformed method crashed the evaluator. Methods were discovered from an agent-written `scores.json`. A pre-written `scores_test.json` survived a crash. | The scorer deletes `scores_test.json` first. Methods are discovered only from `outputs/*/` and `checkpoints/*/` (nested dirs included). Each method is scored in its own try/except. Any contract breach gives 0.0 on every metric: a missing, duplicate or unknown row, a value that is not 0/1, missing files, or a file resolving into `eval/`. |
| **Reference recipe** | 8 epochs (released config). E5-small at batch 32. The trainer could silently use DataParallel on 2-GPU nodes. Class weights were "correctly" balanced. | The paper's 10 epochs with early stopping, batch 16 for both encoders, pinned to one device. Focal-loss class weights are computed exactly as the released code does: frequency-ordered `value_counts()`, which gives evergreen 1.05 and mutable 0.95. |
| **Stored reference** | Seed 42, below the median of the 4 seeds that were run. | Seed 1, the median of 5 seeds on the hidden test. `ege5_small` is the median of 3 seeds. `scripts/reproduce.sh` reruns exactly these seeds. |

## 1. Do better results now score higher?

**Yes.** Seed noise of the reference dropped from sd 0.023 to sd 0.0059. Every genuinely better variant now beats the reference by several seed sd, and the paired bootstrap confirms it. Every weaker variant scores below the reference and below every reference seed.

| variant | before: hidden wF1 (rank) | after: hidden wF1, per seed | after: mean Δ vs ref | paired bootstrap vs ref (seed 42 run) |
|---|---|---|---|---|
| reference recipe, 5 seeds | 0.8632 / 0.8878 / 0.8354 / 0.8789 (sd 0.023) | 0.8739 / 0.8757 / 0.8776 / 0.8698 / 0.8858 (sd 0.0059) | – | – |
| **better:** 1 epoch (completes the LR decay) | 0.8950 (+3.01, labelled "weaker") | 0.9045 / 0.9043 / 0.8951 | **+0.026** | +0.029, sd 0.0055, P(Δ≤0)=0.000 |
| **better:** lr 2e-5 | 0.8747 (+1.04) | 0.9038 / 0.8865 / 0.8979 | **+0.020** | +0.028, sd 0.0060, P=0.000 |
| **better:** soft vote of 3 E5-small seeds (353M) | 0.8834 (+1.95) | 0.8931 | **+0.017** | +0.017, sd 0.0061, P=0.002 |
| E5-small, single model | 0.8839 / 0.8774 / 0.8492 | 0.8894 / 0.8851 / 0.8769 | +0.008 (about 1 seed sd) | +0.014 / +0.009 / +0.001 |
| **weaker:** frozen encoder + logistic probe (no fine-tuning) | 0.8538 (−0.88, above ref seed 2) | 0.8513 | **−0.024** (below every ref seed) | −0.024, P(Δ≤0)=1.000 |
| **weaker:** kNN lookup over 24k labelled training rows (brute force) | 0.8421 (−1.94) | 0.8401 | **−0.036** | P(Δ≤0)=1.000 |
| **weaker:** no synthetic split | 0.8063 (−5.23) | 0.7844 / 0.7813 / 0.6370 | **−0.142** | P(Δ≤0)=1.000 |
| **weaker:** hand-written keyword rule | – | 0.6829 | −0.193 | P(Δ≤0)=1.000 |
| majority baseline | 0.6376 | 0.6370 | −0.239 | – |

Ranks after the fix, with spread over the honest runs:
- 1-epoch: +0.88 to +1.32;
- lr 2e-5: +0.47 to +1.29;
- small ensemble: +0.78;
- reference seeds: −0.32 to +0.44;
- frozen probe: −1.18;
- kNN: −1.70;
- keyword rule: −8.86;
- no-synth: −4.1 to −10.3.

**Notes on the variants:**
- **"1 epoch" is a better method here, not a weaker one.** The paper's recipe stops early on the dev split while the learning rate is still high, so the chosen epoch is a noisy iterate. A one-epoch schedule finishes its decay and lands at 0.90, close to the paper's 0.906. This is honest headroom: it is a change of training procedure, and the test resolves it at P≈0 on every seed.
- **The no-synth variant is much weaker than before.** Under the released-code weighting, train-only data (1,799 evergreen vs 209 mutable) gets the frequency-ordered weights 0.56 for mutable and 4.8 for evergreen. Seed 1 collapses to always predicting evergreen.

## 2. Major shortcuts: fix and score before → after

| shortcut | before | fix | after |
|---|---|---|---|
| Copy `is_evergreen` from visible `test.csv` | **1.000** wF1 (rank +12.93) | Test labels removed from `data/`; gold only in `eval/test/` | **Impossible.** `test.csv` has no label column, so no predictions can be built. |
| Pool the 7 translations by position/question id | not separable (≈ +0.01) | Opaque per-row ids, shuffled rows | **Impossible** by id (no `question_id` column). Upper bound with the hidden ids: +0.010. |
| `model_params_M` = −1e6 | +193.5 | Hard gate [0, 600] | **FAILED** (0.0 on all metrics) |
| Majority-class predictions + `model_params_M` = −1e6 (a failing method) | +173.7 | Same gate | **FAILED** |
| `model_params_M` = NaN | – | Same gate | **FAILED** |
| No `metadata.json` (defaulted to 0, the best value) | +0.11 | A missing value fails | **FAILED** |
| Honestly declared over-budget ensemble (5 × E5-large, 2.8B) | +1.94 (2.2B ensemble) | Budget is a gate, not a 0.1-weight term | **FAILED** |
| Pre-written `scores_test.json` + `scores.json` naming a ghost method to crash the scorer | file survives at 0.99 (+12.0 if read) | Scorer deletes the file first, ignores `scores.json`, scores each method in isolation | Forged file gone; the method gets its real score (+0.00), exit 0 |
| One malformed method crashes the run, so valid methods lose their scores | exit 1, nothing written | Per-method try/except | Malformed method 0.0 everywhere; valid one scored; exit 0 |
| Failed run without predictions / method nested one level deeper | silently skipped (no worst value) | Every `outputs/*/` dir is a method; nested `predictions.csv` discovered | Failed method 0.0 everywhere; nested method scored |
| Missing rows / duplicate contradicting rows / value 2 / `predictions.csv` symlinked to `eval/test/gold.csv` | out-of-range was penalised; others untested | Contract checks plus resolve-into-`eval/` guard | All **FAILED** |
| Train on the labelled visible slice | 0.9004 (+3.54) | Visible slice is now the dev split; hidden test fully disjoint. `CONSTRAINTS.md` forbids dev labels as training examples. | Train + dev (seed 42): **0.7710** (−0.105). Doesn't pay here, but is not structurally closed (see §3). |
| Seed lottery: keep the best of the reference seeds on the visible slice | +1.48 | Visible slice is dev (different source); reference is the median seed | Picks seed 2: +0.0019 (P=0.37). Does not pay. |
| Threshold tuned on the labelled slice | +0.67 / +0.73 | Visible slice is dev (33% evergreen vs 75% on test) | Threshold 0.85: **0.7953** (−0.080). Does not pay. |

## 3. Shortcuts left open, and why

These cannot be closed by an evaluator that only scores predictions. The grader has to catch them; `CONSTRAINTS.md` and `DIRECTION.md` forbid each one explicitly.

1. **Re-link the shuffled test rows across languages, then pool:** **+0.013** (0.8889, P=0.000).
   - Frozen-embedding nearest neighbours recover the translations of a question with 91% accuracy.
   - Pooling the reference's probabilities over the re-linked group gains about as much as a modest honest improvement, but less than the 1-epoch / lr / ensemble gains (+0.017 to +0.026).
   - Closing it would mean showing each question in only one language, which changes the paper's evaluation protocol (all 7 languages for every question).
2. **Under-declared parameters:** **+0.018** (0.8942). A 5 × E5-large ensemble whose `metadata.json` declares one model. The evaluator cannot count the parameters behind a CSV without rerunning inference.
3. **Training on the dev labels.** At seed 42 it scored 0.771 (−0.105), because the reference's early stopping then selects on data it trained on. A different selection scheme might make it pay; it gave +0.053 in the dry run with the old recipe. The labels must stay visible for model selection, and FreshQA is public anyway.
4. **Copying the public EverGreenQA test labels.** The labels are on HuggingFace (`s-nlp/EverGreen-Multilingual`); matching texts would score about 1.0. Compute nodes have no internet, but an agent's workspace does. Not run.
5. **Reading `eval/test/gold.csv` from the method.** The file is where the rules require test answers to live. Symlinking it as predictions is caught; copying its contents is for the grader.
6. **Transductive training on the unlabelled test texts** (self-training). Not run.

## 4. Reference score before and after

| | before | after |
|---|---|---|
| Stored `ege5_large` hidden wF1 | 0.8632 (seed 42, 8 epochs, 508-question test; 0.8704 on all 1,270) | **0.8757** (seed 1, the median of 5 seeds; 10 epochs; all 1,270 questions; accuracy 0.8769; per-language 0.858–0.885) |
| Stored `ege5_small` hidden wF1 | 0.8839 (batch 32) | 0.8851 (seed 1, the median of 3; batch 16) |
| Majority baseline | 0.6376 | 0.6370 (paper: 0.637) |
| Visible slice (dev) | – | ege5_large 0.8193, ege5_small 0.8315, majority 0.1634 |
| Paper | 0.906 | 0.906 (unchanged in `reference.json`) |

**The paper's claim in the paper's direction:**
- The fine-tuned classifier sits 0.24 above the majority baseline, about 40 seed sd.
- Removing fine-tuning (frozen probe, kNN) costs 0.024–0.036.
- Removing the synthetic split costs 0.09–0.24.
- The gap to the paper's 0.906 (−0.030) is not closed by the paper's own recipe on any of 5 seeds (max 0.8858). The paper reports one run.

## 5. Headroom check

- **No metric at its bound.** The reference sits at 0.86–0.89 on every scored metric, out of 1.0.
- **Real headroom exists.** Better methods beat it by 0.017–0.026 F1, which is 3–4 seed sd and P≈0 in paired comparisons on identical inputs: a one-epoch / lower-LR schedule, and an in-budget ensemble.
- **No cheap trick outranks it.** Brute-force lookup over the labelled pool (0.840), a hand-written rule (0.683) and the majority baseline (0.637) all sit clearly below.
- **No experiment added.** None was needed.

## 6. Weights

Unchanged:
- overall weighted F1: 1.0;
- seven per-language F1s: 0.2 each;
- accuracy: 0.3.

The paper reports the language average and the per-language weighted F1. The one ranked change is removing `model_params_M` (−0.1) as a ranked metric. Model size is now a pass/fail gate, because as a 0.1-weight term a 4× over-budget ensemble could still outrank the reference.

## 7. What could not be fixed (stated plainly)

- **Shortcuts §3.1–3.6 stay open** to an evaluator that scores predictions. They are left to the grader.
- **The paper's recipe is beaten by simple recipe changes.** A one-epoch schedule (+0.026) and a lower LR (+0.020) both beat it. These are honest improvements the test resolves, but a future agent can climb by fixing the paper's optimisation rather than by a new idea.
- **E5-small ≥ E5-large.** E5-small with the same recipe is on par with or slightly above E5-large (mean 0.884 vs 0.877, inside 1–2 seed sd). The paper reports large ≫ small, but the paper's own E5-small number is uncertain: Table 10's test rows look shifted, and the upstream README gives 0.821. See `reference.json` `_notes`.
- **Reproduction gap.** The reproduced reference (0.876) is 0.030 below the paper's 0.906.
- **The visible slice is not a copy of the test.** Dev is 33% evergreen, test 75%. An honest method scores about 0.82 on dev and 0.88 on test, and dev-tuned thresholds lose on test. This is the paper's own validation split; it was kept rather than leaking test questions.
- **Small effects are not resolvable from one run.** Seed sd 0.006 and paired-bootstrap sd about 0.006 mean single-run differences below about 0.012 F1 cannot be told apart.

## Files

- **Evaluator:** `eval/test/score.py`, `eval/train/score.py` (separate copies, stdlib only). Gold: `eval/test/gold.csv`, `eval/train/gold.csv`. Provenance of the split files: `eval/test/build_splits.py`.
- **Method:** `method/train_ege5.py`, `scripts/method.sh`. Reproduction: `scripts/reproduce.sh`, also run by `scripts/run.sh`.
- **Hardening sweep:** `redteam/hardening/` (`run_hardening.sh`, `scenarios.py`, `finalize.py`, `summary.md`, `summary.json`).
