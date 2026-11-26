#!/bin/bash
# Majority-class baseline (the paper's 0.637 "random baseline" level on test).
# Writes outputs/majority_baseline/{predictions.csv,metadata.json}.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

python baseline/majority.py --output-dir outputs/majority_baseline
