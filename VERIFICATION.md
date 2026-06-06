# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`. The claimed milestone is justified: the method implements the paper's classifier training pipeline, saved predictions exist for the main multilingual classification task, and the reproduced scores clearly exceed the baseline while adding a second encoder-size setting.

## Issues Found
- **Critical: train/test method discovery filtered out future methods.** `eval/train/score.py` and `eval/test/score.py` intersected discovered method keys with `scoring/reference.json`, so a future scientist's new method name would not be scored.
- **Minor: method-safe constraints leaked a specific base encoder.** `scoring/CONSTRAINTS.md` named the paper's encoder instead of expressing the intended compact-model constraint generically.
- **Minor: stale ignored output artifact.** `outputs/majority` duplicated the canonical `outputs/random_baseline` baseline and could be picked up by generalized method discovery.
- **Infrastructure limitation: root system files are dirty but read-only.** `README.md` and `manifest.json` are mounted as device files, and `trajectory/` is mounted read-only with deleted tracked logs. `git restore` cannot repair these paths from inside the workspace. They are not part of the reproduction package or gym interface.

## Fixes Applied
- Removed the `reference.json` method-key filter from `eval/train/score.py` and `eval/test/score.py`; both scripts now enumerate every method with a valid prediction artifact.
- Rewrote the model constraint in `scoring/CONSTRAINTS.md` as a 560M-parameter budget without naming the paper's encoder.
- Deleted the stale ignored `outputs/majority` artifact.
- Verified HuggingFace model sources resolve with HTTP 200 responses.
- Reran `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can run the packaged method and compare against `scores.json`; from-scratch agents can use the method-agnostic problem, data, and evaluator without importing from `method/`. The scoring rewards weighted F1 and cross-language robustness while keeping model size as a constraint.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the central multilingual evergreen classification claim is reproduced; downstream self-knowledge, QA filtering, and retrieval-behavior claims are not included.
