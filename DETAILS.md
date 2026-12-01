# Overview

- **Paper ID:** 2505.21115
- **Title:** Will It Still Be True Tomorrow? Multilingual Evergreen Question Classification to Improve Trustworthy QA
- **Domain:** NLP / Trustworthy Question Answering
- **TL;DR:** The paper studies whether factual questions have stable or time-varying answers and trains a multilingual E5 classifier for that binary temporality task.

## Short Summary
The paper introduces EverGreenQA, a seven-language dataset of factual questions labeled as evergreen or mutable. It benchmarks prompted LLMs and uncertainty signals, then trains EG-E5, a multilingual E5 sequence classifier. EG-E5 is the strongest reported classifier on the main weighted-F1 benchmark and is also used to analyze QA dataset filtering, self-knowledge estimation, and retrieval behavior.

## Key Results
- EG-E5 reports 0.906 average weighted F1 on the multilingual test split.
- The random baseline is reported at 0.637 weighted F1.
- The paper reports strong per-language EG-E5 performance across Latin and non-Latin scripts.

---

# Problem Definition

## Research Question
Given a factual user question in one of several languages, predict whether its answer is temporally stable or likely to change over time. The label space is binary: evergreen questions have answers that almost never change, while mutable questions have answers that can change over several years or less.

## Why It Matters
Question-answering systems need to know when static knowledge is likely to be outdated. A reliable temporality classifier can flag questions that need retrieval, help curate QA benchmarks, and support fairer evaluation of model factuality.

## Success Criteria
A successful system achieves high weighted F1 on the multilingual held-out EverGreenQA test split, works across all seven languages, and does so without relying on a very large generative model or test-label leakage.

---

# Paper's Method

## Key Contribution
The paper introduces EverGreenQA, a multilingual dataset for evergreen question classification, and EG-E5, a lightweight multilingual classifier that outperforms prompted LLMs and prior temporality heuristics on this task.

## Approach
EG-E5 fine-tunes a multilingual E5 encoder as a binary sequence classifier.
- The released training pipeline converts multilingual rows into language-specific text examples and trains one classifier across all seven languages.
- It trains on the released train plus synthetic training split, validates each epoch on the dev split (FreshQA-derived), and keeps the epoch with the best dev weighted F1.

Settings, from the paper's Appendix A and the released code:
- model `intfloat/multilingual-e5-large-instruct`;
- 10 epochs with early stopping (patience 3);
- learning rate 4.676e-5, batch size 16, warmup 500, weight decay 0.01, max length 128, fp16;
- focal loss (gamma 2, alpha 0.25) with per-class weights computed as in the released code.

`method/train_ege5.py` implements this. `scripts/method.sh` runs it.

## Main Claims
Primary claim: a fine-tuned multilingual E5 classifier can identify evergreen questions better than general-purpose prompted LLMs and prior methods while remaining lightweight.

Secondary claims: evergreen probability helps self-knowledge estimation, QA datasets contain non-trivial mutable-question fractions, and evergreen predictions correlate strongly with GPT-4o retrieval behavior.

---

# Evaluation

## Metrics
- **Primary metric:** weighted F1 for binary evergreen (1) vs mutable (0) classification, over every (question, language) row of the test split. Each class is weighted by its support.
- **Per-language weighted F1:** for Russian, English, French, German, Hebrew, Arabic and Chinese.
- **Accuracy:** secondary.

Model size is a hard constraint. A method must declare at most 600M parameters in total, across all models it uses, or it is scored as failed (0.0 on every metric).

## Data and protocol
- **`data/evergreenqa/train.csv` and `train_synth.csv`:** wide CSVs, one row per question with one column per language, labelled. These are the training data.
- **`data/evergreenqa/dev.csv`:** long format (`id, language, text, is_evergreen`), labelled. A validation split from a different source, with about 33% evergreen.
- **`data/evergreenqa/test.csv`:** long format (`id, language, text`), unlabelled. 1,270 questions × 7 languages = 8,890 rows, about 75% evergreen. The ids are opaque and the rows shuffled, so each row stands on its own.

A method writes `outputs/<method>/predictions.csv` with columns `split, id, prediction`. It has one row for every row of `dev.csv` (`split=dev`) and of `test.csv` (`split=test`), and `prediction` is 0 or 1. It also writes `outputs/<method>/metadata.json` with `{"model_params_M": <total parameters in millions>}`.

- **`scripts/evaluate.sh` / `scripts/evaluate_train.sh`:** score the dev rows of every method on disk.
- **Hidden test:** scores the test rows with the same metrics.

Neither script trains a model or imports from `method/`.

## Baselines and Targets
- **Majority class:** always predicting the majority class gives weighted F1 0.637 on the test split, the level of the paper's reported "random baseline" (0.637).
- **Paper's best system:** 0.906 average weighted F1 on the multilingual test split. Per language: 0.910 Russian, 0.913 English, 0.909 French, 0.910 German, 0.904 Hebrew, 0.900 Arabic and 0.897 Chinese.
- **Gym reference:** that system, retrained here at the paper's settings. Its scores are in `scoring/scores_test.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 34m | **GPU**: 0.3h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:05] - none
- Audited workspace and found only scaffolding, examples, and no real method/eval implementation.
- Added released EverGreenQA data, EG-E5 training code, independent scoring code, baseline, scripts, and documentation.
- Downloaded `intfloat/multilingual-e5-large-instruct` for offline compute-node use.
- Verified the baseline scoring pipeline; EG-E5 has not run yet, so milestone remains `none`.

### [2026-06-05 08:35] - core_claim
- Full EG-E5-large fine-tuning ran successfully on one GPU using the released EverGreenQA train plus synthetic splits.
- Reproduced weighted F1 is 0.8704 versus the 0.6370 baseline and the paper's 0.906 target.
- Model parameter count is 559.892M, matching the paper's lightweight classifier setting.

### [2026-06-05 08:45] - core_claim_plus
- Ran the same EG-E5 training and evaluation pipeline with the E5-small encoder setting.
- Reproduced E5-small weighted F1 is 0.8902 versus the paper's 0.836 target and the 0.6370 majority baseline.
- Added the small-model result to `scoring/scores.json`, covering a second model-size setting without changing the method or evaluator.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim_plus
- Continuing-agent audit confirmed the implementation is the paper's EG-E5 procedure, not a surrogate.
- Verified `scripts/evaluate.sh` works standalone on saved predictions and `python validate.py --compare` passes.
- Kept milestone at `core_claim_plus`; secondary claims would require new downstream QA/LLM-output experiments beyond the existing validated gym.

### [2026-06-05 08:35] - core_claim_plus
- Validated the packaged EG-E5 reproduction with `python validate.py --compare`.
- Reproduced the paper's central multilingual evergreen classification claim with EG-E5-large and added an E5-small encoder setting.
- Scores show EG-E5-large at 0.870 weighted F1 versus 0.637 baseline, and EG-E5-small at 0.890 weighted F1.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

### [2026-06-06 22:00] - core_claim_plus
- Final validation job completed successfully with return code 0.
- `python validate.py --compare` passes locally with method/eval separation checks and train/test evaluator checks.
- No additional GPU run was submitted because the remaining paper claims require separate downstream QA, self-knowledge, and retrieval experiments beyond the completed central classifier reproduction.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

### [2026-06-06 22:00] - core_claim_plus
- Final validation job completed successfully with return code 0.
- `python validate.py --compare` passes locally with method/eval separation checks and train/test evaluator checks.
- No additional GPU run was submitted because the remaining paper claims require separate downstream QA, self-knowledge, and retrieval experiments beyond the completed central classifier reproduction.

### [2026-06-06 21:56] - core_claim_plus
- Re-audited the final package and re-ran `python validate.py --compare`; all scoring and structural checks passed.
- Sidecar integrity review found no surrogate-method or eval-separation blocker.
- Clarified documentation for the paper-aligned baseline key and the E5-small reference source.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

### [2026-06-06 22:00] - core_claim_plus
- Final validation job completed successfully with return code 0.
- `python validate.py --compare` passes locally with method/eval separation checks and train/test evaluator checks.
- No additional GPU run was submitted because the remaining paper claims require separate downstream QA, self-knowledge, and retrieval experiments beyond the completed central classifier reproduction.

### [2026-06-06 21:56] - core_claim_plus
- Re-audited the final package and re-ran `python validate.py --compare`; all scoring and structural checks passed.
- Sidecar integrity review found no surrogate-method or eval-separation blocker.
- Clarified documentation for the paper-aligned baseline key and the E5-small reference source.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 3.1h
- **Jobs**: 10 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:33] - core_claim
- Reproduced the paper's central EG-E5 multilingual evergreen classification claim.
- `ege5_large` reached 0.8704 weighted F1 on the full seven-language test split versus the paper's 0.906 target and 0.637 random baseline.
- Evaluation uses method-written prediction artifacts and passes import-separation validation.

### [2026-06-05 08:50] - core_claim_plus
- Confirmed an additional EG-E5 encoder-size setting: `ege5_small` reached 0.8902 weighted F1 versus the paper's 0.836 small-model target.
- `python validate.py --compare` passes, and both GPU job records show completed runs with return code 0.

### [2026-06-05 08:39] - core_claim_plus
- Continuing-agent audit restored the reset milestone after checking `method/`, `eval/`, scripts, scoring files, and saved prediction artifacts.
- Standalone evaluation reads method-written predictions for `random_baseline`, `ege5_large`, and `ege5_small`; no paper scores are hardcoded into reproduced results.
- `python validate.py --compare` passes with import-separation, output-contract, and reference-score checks.

### [2026-06-06 22:00] - core_claim_plus
- Final validation job completed successfully with return code 0.
- `python validate.py --compare` passes locally with method/eval separation checks and train/test evaluator checks.
- No additional GPU run was submitted because the remaining paper claims require separate downstream QA, self-knowledge, and retrieval experiments beyond the completed central classifier reproduction.

### [2026-06-06 21:56] - core_claim_plus
- Re-audited the final package and re-ran `python validate.py --compare`; all scoring and structural checks passed.
- Sidecar integrity review found no surrogate-method or eval-separation blocker.
- Clarified documentation for the paper-aligned baseline key and the E5-small reference source.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
