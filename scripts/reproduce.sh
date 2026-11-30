#!/bin/bash
# Reproduce the gym's reference results end-to-end (inside the compute container,
# workspace at /home/user, data and models fetched by scripts/download.sh).
#
#   1. majority-class baseline            -> outputs/majority_baseline/
#   2. EG-E5, multilingual-e5-large-instruct -> outputs/ege5_large/   (the gym reference)
#   3. EG-E5, multilingual-e5-small          -> outputs/ege5_small/
#   4. score every method on the dev slice (scoring/scores.json, scoring/scores_train.json)
#      and on the hidden test (scoring/scores_test.json)
#
# Both encoders use the paper's settings (10 epochs with early stopping,
# lr 4.676e-5, batch size 16). Training is deterministic given the seed; the
# seeds below are the median-seed runs of the 5-seed (large) / 3-seed (small)
# sweeps in redteam/hardening/, which are the stored reference scores.

set -e

cd /home/user

LARGE_SEED="${LARGE_SEED:-42}"
SMALL_SEED="${SMALL_SEED:-42}"

rm -f scoring/scores.json
bash scripts/baseline.sh

METHOD_KEY=ege5_large \
MODEL_NAME=data/downloads/multilingual-e5-large-instruct \
SEED="${LARGE_SEED}" \
bash scripts/method.sh

METHOD_KEY=ege5_small \
MODEL_NAME=data/downloads/multilingual-e5-small \
SEED="${SMALL_SEED}" \
bash scripts/method.sh

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
