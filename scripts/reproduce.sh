#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rm -f scoring/scores.json
bash scripts/baseline.sh

METHOD_KEY=ege5_large \
MODEL_NAME=data/downloads/multilingual-e5-large-instruct \
OUTPUT_DIR=checkpoints/ege5_large \
PREDICTIONS=outputs/ege5_large/predictions.csv \
EPOCHS=8 \
BATCH_SIZE=16 \
bash scripts/method.sh

METHOD_KEY=ege5_small \
MODEL_NAME=data/downloads/multilingual-e5-small \
OUTPUT_DIR=checkpoints/ege5_small \
PREDICTIONS=outputs/ege5_small/predictions.csv \
EPOCHS=8 \
BATCH_SIZE=32 \
bash scripts/method.sh

python validate.py --compare
