#!/bin/bash
# Weaker variant: reference method without the synthetic training split (train.csv only).
# Trained on one device (redteam/common/train_single_device.py), like the gym's reference.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-large-instruct --epochs 8 --batch-size 16 --seed 42 --train-synth /home/user/redteam/bs32_weak_no_synth/empty_synth.csv
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
