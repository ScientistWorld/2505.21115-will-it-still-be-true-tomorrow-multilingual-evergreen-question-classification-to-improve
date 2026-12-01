# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.

### [2026-12-01] - core_claim_plus
- Hardened gym (see `HARDENING.md`). The reference is EG-E5 at the paper's settings, the median of 5 seeds: hidden weighted F1 0.8757, against the paper's 0.906 and the 0.637 baseline. E5-small: 0.8851.
- `python validate.py --compare` passes.
