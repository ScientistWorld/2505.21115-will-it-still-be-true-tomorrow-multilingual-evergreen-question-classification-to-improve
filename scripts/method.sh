#!/bin/bash
# Run the paper's EG-E5 method (fine-tuned multilingual E5 classifier).
# Writes model weights to checkpoints/<key>/ and dev+test predictions to
# outputs/<key>/predictions.csv (+ metadata.json).
#
# Usage:
#   bash scripts/method.sh                      # E5-large-instruct reference
#   METHOD_KEY=ege5_small MODEL_NAME=data/downloads/multilingual-e5-small bash scripts/method.sh

set -e

cd /home/user

METHOD_KEY="${METHOD_KEY:-ege5_large}"
MODEL_NAME="${MODEL_NAME:-data/downloads/multilingual-e5-large-instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/${METHOD_KEY}}"
PREDICTIONS="${PREDICTIONS:-outputs/${METHOD_KEY}/predictions.csv}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-42}"

python method/train_ege5.py \
  --model-name "${MODEL_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --predictions "${PREDICTIONS}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --seed "${SEED}" \
  --local-files-only

# Intermediate Trainer checkpoints (optimizer states) are not needed afterwards.
rm -rf "${OUTPUT_DIR}"/checkpoint-*
