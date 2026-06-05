# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 08:33] - core_claim_plus
- Continuing-agent audit confirmed the implementation is the paper's EG-E5 procedure, not a surrogate.
- Verified `scripts/evaluate.sh` works standalone on saved predictions and `python validate.py --compare` passes.
- Kept milestone at `core_claim_plus`; secondary claims would require new downstream QA/LLM-output experiments beyond the existing validated gym.

### [2026-06-05 08:35] - core_claim_plus
- Validated the packaged EG-E5 reproduction with `python validate.py --compare`.
- Reproduced the paper's central multilingual evergreen classification claim with EG-E5-large and added an E5-small encoder setting.
- Scores show EG-E5-large at 0.870 weighted F1 versus 0.637 baseline, and EG-E5-small at 0.890 weighted F1.

## Stop Justification
- Completed at milestone `core_claim_plus`.
