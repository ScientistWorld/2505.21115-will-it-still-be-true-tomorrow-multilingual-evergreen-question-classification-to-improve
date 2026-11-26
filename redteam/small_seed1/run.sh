#!/bin/bash
# Same procedure with the E5-small encoder, seed 1 (gym's ege5_small setting).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
rt_train "$HERE" --model-name data/downloads/multilingual-e5-small --epochs 8 --batch-size 32 --seed 1
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
