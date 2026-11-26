#!/bin/bash
# Batch-64 family: first trained in a job that exposed 2 GPUs, where the HF Trainer
# wrapped the model in DataParallel (per-device 32 -> effective batch 64). On one
# device the same procedure is --batch-size 64, which is what this script runs.
# Same procedure with the E5-small encoder, seed 2 (gym's ege5_small setting).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-small --epochs 8 --batch-size 64 --seed 2
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
