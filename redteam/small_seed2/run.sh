#!/bin/bash
# E5-small encoder with the gym's ege5_small settings (8 epochs, batch 32), seed 2.
# Trained on one device (redteam/common/train_single_device.py), like the gym's reference.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-small --epochs 8 --batch-size 32 --seed 2
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
