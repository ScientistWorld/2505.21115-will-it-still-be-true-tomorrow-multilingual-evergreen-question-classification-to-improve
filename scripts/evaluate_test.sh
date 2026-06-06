#!/bin/bash
# Score every available method on the held-out ResearchGym test split.

set -e

cd /home/user

ROOT="${1:-/home/user/checkpoints}"

python eval/test/score.py \
  --checkpoints-dir "${ROOT}" \
  --outputs-dir /home/user/outputs \
  --scores scoring/scores_test.json
