#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MODEL_NAME="${MODEL_NAME:-data/downloads/multilingual-e5-large-instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/ege5_large}"
PREDICTIONS="${PREDICTIONS:-outputs/ege5_large/predictions.csv}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"

python method/train_ege5.py \
  --model-name "${MODEL_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --predictions "${PREDICTIONS}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --local-files-only

bash scripts/evaluate.sh ege5_large "${PREDICTIONS}"
