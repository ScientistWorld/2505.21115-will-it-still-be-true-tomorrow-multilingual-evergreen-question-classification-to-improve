# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
