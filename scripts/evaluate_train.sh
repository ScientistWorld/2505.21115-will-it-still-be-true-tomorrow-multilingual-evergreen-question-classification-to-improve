#!/bin/bash
# Score every available method on the visible ResearchGym train split.

set -e

cd /home/user

ROOT="${1:-/home/user/checkpoints}"

python eval/train/score.py \
  --checkpoints-dir "${ROOT}" \
  --outputs-dir /home/user/outputs \
  --scores scoring/scores_train.json
