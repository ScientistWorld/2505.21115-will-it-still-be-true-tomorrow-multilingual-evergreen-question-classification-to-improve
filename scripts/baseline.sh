#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

# The paper reports a 0.637 "random baseline" for weighted F1. On the released
# split this is the deterministic majority-class baseline level; keep the
# reference method key for paper-score alignment but make the implementation
# explicit in baseline/majority.py and metadata.
python baseline/majority.py --output-dir outputs/random_baseline "$@"
bash scripts/evaluate.sh random_baseline outputs/random_baseline/predictions.csv
