#!/bin/bash
# Standard development-time evaluation: scores every method on disk on the
# visible dev slice and writes scoring/scores.json (same numbers as
# scripts/evaluate_train.sh). Uses only eval/ code; never imports method/.
#
# Prediction contract (see eval/train/score.py):
#   outputs/<method>/predictions.csv  columns split,id,prediction (extra columns ignored)
#     one row per row of data/evergreenqa/dev.csv (split=dev) and of
#     data/evergreenqa/test.csv (split=test), keyed by that row's id;
#     prediction 1=evergreen, 0=mutable
#   outputs/<method>/metadata.json    {"model_params_M": <params of all models used, <= 600>}
# Test labels are not in the workspace: the test rows are scored only by the
# hidden test (scripts/evaluate_test.sh).

set -e

cd /home/user

mkdir -p scoring
python eval/train/score.py --scores scoring/scores.json
