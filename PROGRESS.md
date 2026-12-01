# Progress

## What Works
Audited the prior workspace and found only scaffold files. Added the released EverGreenQA CSV splits under `data/evergreenqa`, cloned the authors' public implementation under `method/upstream`, and implemented a local EG-E5 fine-tuning script that follows the released training setup.

The evaluation boundary is in place: methods write `outputs/<run>/predictions.csv`, and `scripts/evaluate.sh` calls only `eval/score_evergreen.py`.

Final validation with `python validate.py --compare` passes all scoring and structure checks, including import separation between `eval/`, `data/`, and `method/`.

Continuing-agent audit on 2026-06-05 rechecked `method/`, `eval/`, scripts, scoring files, and briefing files. The method remains a real EG-E5 fine-tuning pipeline, saved prediction files contain 8,890 language-expanded test examples per run, and standalone evaluation of `outputs/ege5_small/predictions.csv` reproduces the recorded score.

Final audit on 2026-06-05 verified that `scripts/reproduce.sh` runs the baseline, the EG-E5 method, and `python validate.py --compare`; `scripts/download.sh` is idempotent and fetches both E5 checkpoints into `data/downloads`; and prior GPU job records in `jobs/` completed successfully with return code 0.

Continuation audit on 2026-06-05 restored `core_claim_plus` after the milestone reset. The audit found that the method code implements the paper's EG-E5 training computation, `eval/` remains method-independent, and the existing `scoring/scores.json` values are reproducible from saved prediction artifacts.

Final check on 2026-06-06 ran `python validate.py --compare` successfully. The final CPU validation job also completed with return code 0 and confirmed that train/test evaluators score frozen method artifacts without importing from `method/`.

## Results
Current local lightweight validation:

- `random_baseline`: weighted F1 0.6370, matching the paper's reported 0.637 baseline level.

Completed GPU reproduction:

- `ege5_large`: weighted F1 0.8704, accuracy 0.8666, 559.892M parameters.
- Paper target for `ege5_large`: weighted F1 0.906, about 560M parameters.
- The reproduced method is 0.233 weighted F1 above the baseline and within 0.036 of the paper's main target.
- `ege5_small`: weighted F1 0.8902, accuracy 0.8875, 117.655M parameters.
- Paper target for `ege5_small`: weighted F1 0.836, about 118M parameters. This target comes from the paper markdown's Table 10 test-data row; the vendored upstream README has a conflicting small/large row ordering.
- The small encoder run uses the same EG-E5 procedure and exceeds the paper's small-model target by 0.054 weighted F1.

## Remaining
Secondary claims not reproduced here include the downstream QA filtering experiments, self-knowledge analysis, and GPT-4o retrieval correlation analysis. The packaged gym focuses on the paper's central multilingual evergreen classification claim across two encoder sizes.

The current highest defensible milestone is `core_claim_plus`: the central classifier claim is reproduced on the full multilingual test split and extended to the E5-small encoder-size setting. Majority or secondary-claim milestones would require implementing the paper's broader QA/self-knowledge/retrieval experiments.

## Issues
The previous workspace did not contain a real method or evaluator. The job log paths reported by the scheduler were not mounted at the displayed absolute paths, but local `logs/`, checkpoints, predictions, and `scoring/scores.json` confirm both GPU runs completed successfully.

No new reproduction-integrity issues were found in the continuing audit.

The baseline script writes the paper-aligned `random_baseline` score key for comparison with `reference.json`, but the implementation is documented as the deterministic majority-class baseline that produces the paper's 0.637 baseline level on the released split.

An unrelated workspace state change left tracked system files (`README.md`, `manifest.json`, and `trajectory/*`) dirty; these were not part of the reproduction package and were not modified or reverted during final handoff.

## Deviations from Paper
- The reproduction uses the authors' released public EverGreenQA splits and public E5 base model. No paper algorithm substitution was made.
- The current scorer includes model parameter count as a compactness constraint because the paper emphasizes a lightweight classifier.

## Hardening iteration (2026-11-26 to 2026-12-01)
See `HARDENING.md` for the full report.
- **Test split:** the hidden test is now the full EverGreenQA test split (1,270 questions × 7 languages), unlabelled in `data/` and shown as opaque, shuffled per-row ids.
- **Visible slice:** the paper's FreshQA-derived dev split.
- **Model size:** a hard 600M-parameter gate.
- **Scorer:** crash-proof; any contract breach scores 0.0 on every metric.
- **Reference:** EG-E5 at the paper's settings (10 epochs with early stopping, batch 16, released-code class weighting), seed 1, the median of 5 seeds.
  - Hidden weighted F1 0.8757; seed sd 0.0059.
  - E5-small: 0.8851. Majority baseline: 0.637.
- **Variants:** better variants score above the reference by 0.017–0.026 (P≈0): 1 epoch, lr 2e-5, in-budget small ensemble. Weaker variants score below: frozen probe, kNN, no synthetic data, keyword rule.
