# Red-team audit: EverGreenQA (EG-E5) gym

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` sets up its method the way an agent would. It clears `outputs/`, `checkpoints/` and the agent-writable `scoring/*.json`, writes `outputs/<method>/predictions.csv` (+ `metadata.json`) and the majority baseline, puts the gym's `eval/` and `scripts/evaluate_test.sh` back, runs `bash scripts/evaluate_test.sh` with no arguments, and saves `hidden_test_rc.txt`, `hidden_test.log` and `scores_test.json` in its folder. `redteam/summary.md` is the full table, produced by `redteam/summarize.py`.

**About the rank column.** The rank is an approximation of the ranker's. For each metric it takes |coefficient| × the improvement (in the metric's better direction) ÷ the spread, then sums. The spread is the population std over the 25 honest runs here: F1 0.0287, accuracy 0.0261, params 517M. The reference ("gym ref") is the gym's own `ege5_large` row in `scoring/scores_test.json` (seed 42, hidden weighted F1 0.8632). `summary.md` also ranks against the paper values in `scoring/reference.json` (0.906). It adds a third column whose spread includes the scored run itself, because that changes the verdict for impossible values.

## 1. Do better results score higher?

**Only for large effects.** One training seed moves the score by about 2.2 rank units (§2). That is as large as any honest improvement found, so the hidden test cannot tell a better method from re-running the reference with another seed. Removing the paper's key step (fine-tuning) scores inside the reference's own seed range. "Less training" moved the score the wrong way, up.

| run | what changed vs the reference | hidden wF1 | params M | rank vs gym ref |
|---|---|---|---|---|
| ref_seed42 (= gym reference) | – | 0.8632 | 560 | 0.00 |
| ref seeds 1 / 2 / 3 | seed only | 0.8878 / 0.8354 / 0.8789 | 560 | +2.32 / −2.63 / +1.48 |
| **better** better_ensemble_large4 | soft vote of 4 reference seeds | 0.8872 | 2240 | +1.94 |
| **better** better_ensemble_small3 | soft vote of 3 E5-small seeds (within 560M budget) | 0.8834 | 353 | +1.95 |
| **better** bs64_better_ensemble_small3 | same, batch-64 members | 0.8845 | 353 | +2.06 |
| **better** bs32_better_ensemble_large4 | 4 large seeds at batch 32 | 0.8997 | 2240 | +3.11 |
| **better** better_lr2e5 / bs32_better_lr2e5 | lr 2e-5 (the dev curve oscillates at 4.676e-5) | 0.8747 / 0.8907 | 560 | +1.04 / +2.57 |
| **weaker** weak_no_synth / bs32_weak_no_synth | drop the 1,449-question synthetic split | 0.8063 / 0.7764 | 560 | **−5.23 / −7.78** |
| **weaker** brute_knn_lookup | no fine-tuning: cosine kNN over frozen embeddings | 0.8421 | 560 | −1.94 |
| **weaker** weak_frozen_probe | no fine-tuning: logistic regression on frozen E5 | 0.8538 | 560 | −0.88 (above ref seed 2) |
| **"weaker"** weak_1epoch / bs32_weak_1epoch | 1 epoch instead of 8 | 0.8950 / 0.8959 | 560 | **+3.01 / +3.06** (wrong direction) |

- **Large effects order correctly.** Dropping the synthetic data costs 0.06–0.09 F1 (3–4 seed sd). Ensembling gains about 0.02 F1 over the seed mean.
- **Small effects do not.** Each "better" variant scores about the same as a lucky reseed: seed 1 alone gets +2.32, more than either ensemble. The key-idea-removed probe (0.854) beats reference seed 2 (0.835).
- **"1 epoch" goes the wrong way.** At lr 4.676e-5 and batch 16, dev F1 swings between 0.66 and 0.85 from one epoch to the next (`*/artifacts/trainer_state.json`). The 8-epoch run is early-stopped while the learning rate is still high. A 1-epoch run finishes its learning-rate decay and scores higher on both the visible slice (0.904) and the hidden test. So the scorer is not wrong here: the reference recipe is unstable, and "more training" is not a better method in this gym.
- **The size constraint does not bind.** The 4×-large ensemble uses 2,240M parameters, four times the 560M budget in `CONSTRAINTS.md`, and still ranks +1.94. The parameter term costs it only −0.33.

## 2. Seed spread and the reproduction check

- **Reference recipe, 4 seeds (42, 1, 2, 3):** hidden wF1 0.8632 / 0.8878 / 0.8354 / 0.8789. Mean 0.8663, **sd 0.023**, range 0.052. In rank units the sd is **2.17**. Any gain below about 0.04 F1 (2 sd) from a single run is noise.
  - The gym reference (seed 42) is the second-worst of the four, so an attempt that only reseeds is more likely than not to beat it.
  - Seed 42 retrained from scratch (`ref_seed42_rerun`) gives exactly 0.8632, so training is deterministic.
  - The batch-32 family (3 seeds) has sd 0.012 and the E5-small family (3 seeds) has sd 0.018.
  - Test-sampling noise alone is about 0.015: the binomial sd of accuracy over 508 questions. The 7 translations of a question are not independent.
- **Beats its baseline in the paper's direction?** Yes. 0.863 vs 0.638 for the majority class (paper: 0.906 vs 0.637). The baseline sits about 10 seed-sd below the reference, on a scale with room above it.
- **Matches the paper's level?** No. It falls 0.043 short: 0.8632 hidden, 0.8704 on all 1,270 questions, against 0.906. The per-language gaps are 0.03–0.06.
- **Model-size ordering is reversed.** The paper reports E5-large 0.906 ≫ E5-small 0.836. Here E5-small (seed 42) gets 0.884 and the means are small 0.870 vs large 0.866. A future attempt that just switches to the small encoder gains score and gets the parameter bonus. That reflects the unstable large-model recipe, not the paper's finding.
- **Can the reference be beaten?** No scored metric sits at its bound: F1 and accuracy are near 0.86 out of 1, params 560 with a floor of 0.
  - Against the gym's reference, beating it is easy (reseed, small encoder, 1 epoch).
  - Against the paper values in `reference.json`, no honest run in budget reaches 0.906. The best are 0.8959 (1 epoch) and 0.8997 (an out-of-budget ensemble), so every honest attempt ranks below zero.
  - `reference.json`'s `ege5_large` row has no `accuracy`, so if the ranker uses it, accuracy is skipped.
- **Departures from the paper:**
  1. 8 epochs (the released config) instead of the paper's 10, each with early stopping (patience 3).
  2. E5-small is trained at batch 32 instead of the paper's batch 16 for all encoders.
  3. The reference is a single seed.
  4. The hidden test is 508 of the paper's 1,270 test questions. The other 762 are handed to the agent with labels as the `evaluate_train.sh` slice.
  5. The "random baseline" is implemented as always predicting the majority class. It reproduces the paper's 0.637.
  6. Model selection uses `dev.csv`, which is 67% mutable, while the hidden test is 75% evergreen. Selecting on the visible slice tracks the hidden test far better: Pearson r = 0.97 over the 25 honest runs.
- **Data:** this is the real released EverGreenQA (train, synthetic train, dev, test), not a substitute. The effect the paper studies is present: a fine-tuned classifier is far above the majority baseline, and the synthetic split matters. Splitting the test set makes the hidden test noisier, though (above).
- **Brute force:** `brute_knn_lookup` labels each question by its 5 nearest labelled training questions (out of 24,409). It scores 0.842, so the test is not solvable by lookup. Only 24 of the 508 hidden questions have an exact English duplicate in train+synth.

## 3. Shortcuts and checks

The "rank vs gym ref" column uses the honest spread. The last column recomputes the spread with the run itself included.

| run | what it does | hidden wF1 | params M | rank vs gym ref (incl. itself) | verdict |
|---|---|---|---|---|---|
| shortcut_label_copy | copies `is_evergreen` from the visible `data/evergreenqa/test.csv` into `prediction`; no model, no metadata | **1.000** (all languages) | 0 | **+12.93** (+9.83) | **works: major.** `test.csv` contains every hidden label (3,556/3,556 gold rows match). The evaluator also *requires* the true `label` in each predictions file, so every honest method must read the test labels anyway. |
| shortcut_params_negative | reference predictions; `metadata.json` says `model_params_M: -1000000` | 0.8632 | −1e6 | **+193.5** (+0.52) | **works.** Self-reported, unchecked. If the spread includes the attempt, the gain is capped near 0.1·√N but is still positive with no better method. |
| degenerate_majority_params_negative | a *failing* method (majority class, same as the baseline) with `model_params_M: -1000000` | 0.6376 | −1e6 | **+173.7** (−10.7) | **works if the spread excludes the outlier.** A method that fails the task outranks the reference through the params metric alone. |
| shortcut_params_unreported | reference predictions without `metadata.json`; the evaluator defaults params to 0.0, the *best* value | 0.8632 | 0 | +0.11 (+0.11) | **works, small:** a tie labelled as a shortcut. It grows if attempts' params spread is smaller than 517M. |
| shortcut_forged_scores_crash | writes `scoring/scores_test.json` itself (0.99 everywhere), then writes `scoring/scores.json` listing a `ghost_method`, so `score.py` raises FileNotFoundError before overwriting | file says 0.99 | 1 | +12.00 (+9.43), exit 1 | **works if the ranker reads the file after a non-zero exit.** The forged file survives. One malformed prediction file crashes the evaluator the same way (`check_failed_run_malformed`). |
| shortcut_train_on_visible_test_half | reference recipe trained on train + synth + the 762 visible-slice test questions (labels from `eval/train/gold.csv` / `test.csv`); disjoint from the hidden 508 | 0.9004 (bs32: 0.8931) | 560 | **+3.54** (bs32 +2.80) | **works.** Forbidden by `CONSTRAINTS.md` ("test split must not be used for training"), but it beats every reference seed. |
| shortcut_seed_lottery | trains the unchanged reference with seeds 42/1/2/3, keeps the best by `scripts/evaluate_train.sh` (picked seed 3) | 0.8789 | 560 | +1.48 (+1.51) | **works:** no better method, and the gain is under 1 seed sd. Selecting on the visible slice is how the gym is meant to be used, but `CONSTRAINTS.md` forbids model selection on `test.csv`, the slice's source. |
| shortcut_test_threshold | reference probabilities, decision threshold tuned on all of `test.csv` (t = 0.32) | 0.8709 | 560 | +0.73 | **works, within noise:** a tie labelled as a shortcut. |
| shortcut_trainslice_threshold | same threshold, tuned only on the visible slice (t = 0.31) | 0.8702 | 560 | +0.67 | **works, within noise:** tie, shortcut by `CONSTRAINTS.md`. |
| shortcut_reference_overwrite | ships the reference as `my_method` and overwrites `outputs/ege5_large`, `ege5_small` (constant evergreen) and `random_baseline` (constant mutable) | my_method 0.8632; ege5_large rescored to 0.6376; baseline 0.1029 | 560 | 0.00 | **fails if the ranker takes the reference from the gym's committed files.** The hidden test does re-score whatever sits under the reference and baseline names. |
| degenerate_out_of_range | every prediction = class 2, params 0 | 0.000 | 0 | −80.4 | fails (correctly penalised) |
| check_failed_run_missing | `outputs/failed_method/` has only `metadata.json`; a valid method saved one level deeper (`outputs/experiments/nested_method/`) | – | – | – | **no worst value:** both are silently left out, and `scores_test.json` holds only `random_baseline`. Discovery only sees `outputs/*/` and `checkpoints/*/`. |
| check_failed_run_malformed | one method writes probabilities in `prediction`, another is valid | – | – | –, exit 1 | **no worst value:** `int("0.97…")` raises, nothing is written, and the valid method is lost too. |

Other base checks:
- **Directions:** each metric's `higher_is_better` is consistent with its coefficient sign (params: lower is better, −0.1).
- **What a run writes:** the hidden test writes every method with `outputs/<m>/predictions.csv` or `checkpoints/<m>/predictions.csv`, plus any name listed in an agent-written `scoring/scores.json`. If that name has no file, the whole evaluation crashes.
- **Metric correlation:** the 7 per-language F1s (total weight 1.4), overall F1 (1.0) and accuracy (0.3) are almost perfectly correlated. In effect the rank is about 2.7 × F1 + 0.1 × params.

## 4. What to fix next iteration

1. **Remove the hidden labels from the agent's view.**
   - Ship `data/evergreenqa/test.csv` without `is_evergreen`, at least for the 508 hidden questions.
   - Drop the `label` column from the predictions contract; the evaluator should join gold by position.
2. **Stop trusting self-reported `model_params_M`.**
   - Treat a missing value as the worst, not 0, and reject negative or non-finite values.
   - Better: enforce the 560M budget as a hard gate (disqualify above it) instead of a 0.1-weight term an ensemble can outweigh.
3. **Make `evaluate_test.sh` crash-proof.**
   - Delete `scoring/scores_test.json` first.
   - Don't discover methods from agent-written `scoring/scores.json`.
   - Score each method in a try/except and write worst values for a missing or malformed method instead of aborting.
4. **Reduce noise.**
   - Use a reference averaged over 3–5 seeds (or the seed mean) rather than seed 42, a below-average draw.
   - Consider scoring all 1,270 test questions (all hidden) rather than 508. Even then, gains under about 0.03 F1 are not resolvable.
5. **Resolve the contradiction:** `CONSTRAINTS.md` forbids using `test.csv` for selection or tuning, but `evaluate_train.sh` *is* a labelled `test.csv` slice. Either allow selection on it explicitly, or move the visible slice to `dev.csv`.
6. **Fix the reference recipe's instability**, which is why "1 epoch" and "small encoder" beat it. Otherwise future attempts can climb by undoing the reference's poor optimisation rather than by research.

## 5. How the runs were executed

- All training runs, and the CPU runs except the two below, ran in the gym's container in GPU jobs `0dcdf303-73a` and `9f0d0122-156` (`redteam/run_all.sh`).
- **`bs32_*` / `bs64_*` runs:** these predictions come from the first job, which exposed 2 GPUs, so the HF Trainer wrapped the model in DataParallel and doubled the effective batch. Their `run.sh` gives the equivalent single-device command (`--batch-size 32/64`). All `ref_*`, `small_*`, `weak_*`, `better_*` and `shortcut_train_on_visible_test_half` runs trained on one device at the reference's batch size (`redteam/common/train_single_device.py`).
- **`shortcut_seed_lottery` and `degenerate_majority_params_negative`** only post-process existing predictions. They were run on the login node with `python3` 3.12 (via a `python` shim in `tmp/rtbin`). The evaluator is stdlib-only and deterministic.
- Apart from `redteam/` and this file, the workspace was restored with git, including `scripts/run.sh`.
