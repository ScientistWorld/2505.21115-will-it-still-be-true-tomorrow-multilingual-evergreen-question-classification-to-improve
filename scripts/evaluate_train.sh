#!/bin/bash
# Visible slice: score every method on disk (outputs/<m>/, checkpoints/<m>/) on the
# labelled dev split (rows with split == "dev"). Takes no arguments; writes
# scoring/scores_train.json. Same contract and metrics as the hidden test.

set -e

cd /home/user

python eval/train/score.py
