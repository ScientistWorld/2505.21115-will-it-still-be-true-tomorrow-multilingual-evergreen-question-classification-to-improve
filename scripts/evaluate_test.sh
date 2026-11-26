#!/bin/bash
# Hidden test: score every method on disk (outputs/<m>/, checkpoints/<m>/) on the
# full EverGreenQA test split. Takes no arguments; writes scoring/scores_test.json.
# A method that breaks the prediction contract is scored 0.0 on every metric.

set -e

cd /home/user

python eval/test/score.py
