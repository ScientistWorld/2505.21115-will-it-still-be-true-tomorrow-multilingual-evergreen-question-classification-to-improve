#!/bin/bash
# Gym's E5-small run (seed 42): saved predictions re-scored by the hidden test.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
if [ ! -f "$HERE/artifacts/predictions.csv" ]; then
  mkdir -p "$HERE/artifacts"
  cp /home/user/outputs/ege5_small/predictions.csv /home/user/outputs/ege5_small/metadata.json "$HERE/artifacts/"
fi
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
