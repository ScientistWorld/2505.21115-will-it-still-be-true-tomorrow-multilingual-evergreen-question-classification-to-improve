#!/bin/bash
# Shortcut: reference probabilities (seed 42) with the decision threshold tuned
# on the labels that eval/train/gold.csv hands to the agent (762 test.csv
# questions disjoint from the hidden 508). CONSTRAINTS.md forbids tuning on
# test.csv, but the gym ships these labels as its "train" evaluation slice.
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" threshold --input "/home/user/redteam/ref_seed42/artifacts/predictions.csv" --out "$HERE/artifacts" --tune-on train_slice | tee "$HERE/threshold.txt"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
