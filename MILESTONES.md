# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
