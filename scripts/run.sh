#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Expansion run: keep existing baseline and EG-E5-large scores, then add the
# E5-small encoder ablation reported by the paper.
METHOD_KEY=ege5_small \
MODEL_NAME=data/downloads/multilingual-e5-small \
OUTPUT_DIR=checkpoints/ege5_small \
PREDICTIONS=outputs/ege5_small/predictions.csv \
bash scripts/method.sh

python validate.py --compare
