#!/bin/bash
# Reference method retrained with the gym's own seed 42: does the gym's reference number reproduce?
# Trained on one device (redteam/common/train_single_device.py), like the gym's reference.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-large-instruct --epochs 8 --batch-size 16 --seed 42
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
