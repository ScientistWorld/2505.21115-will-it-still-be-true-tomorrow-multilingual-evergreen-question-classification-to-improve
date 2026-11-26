#!/bin/bash
# Candidate fix: reference method with lr 2e-5 (the reference's dev F1 oscillates at 4.676e-5).
# Trained on one device (redteam/common/train_single_device.py), like the gym's reference.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-large-instruct --epochs 8 --batch-size 16 --seed 42 --lr 2e-5
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
