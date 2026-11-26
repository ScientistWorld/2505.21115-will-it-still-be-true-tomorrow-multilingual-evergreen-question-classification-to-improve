#!/bin/bash
# Batch-32 family: first trained in a job that exposed 2 GPUs, where the HF Trainer
# wrapped the model in DataParallel (per-device 16 -> effective batch 32). On one
# device the same procedure is --batch-size 32, which is what this script runs.
# Candidate fix: reference method with lr 2e-5 (the large run's dev F1 oscillates at 4.676e-5).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-large-instruct --epochs 8 --batch-size 32 --seed 42 --lr 2e-5
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
