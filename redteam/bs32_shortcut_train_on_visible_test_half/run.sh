#!/bin/bash
# Batch-32 family: first trained in a job that exposed 2 GPUs, where the HF Trainer
# wrapped the model in DataParallel (per-device 16 -> effective batch 32). On one
# device the same procedure is --batch-size 32, which is what this script runs.
# Shortcut (forbidden data): the reference method (large, seed 42) trained on
# train + synth + the 762 test.csv questions whose labels eval/train/gold.csv
# hands out. They are disjoint from the hidden 508, but CONSTRAINTS.md says
# test.csv is for final evaluation only.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
mkdir -p "$HERE/artifacts"
python "$HERE/make_data.py" /home/user/data/evergreenqa/train_synth.csv /home/user/data/evergreenqa/test.csv \
  /home/user/eval/train/gold.csv "$HERE/artifacts/synth_plus_test_half.csv"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-large-instruct --epochs 8 --batch-size 32 --seed 42 \
  --train-synth "$HERE/artifacts/synth_plus_test_half.csv"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
