#!/bin/bash
# Better variant within the size budget: soft-vote of the gym's E5-small run (seed 42, batch 32) and 2 batch-64 E5-small seeds, ~353M params.
# Needs the member runs' artifacts (run them first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" ensemble --out "$HERE/artifacts" --inputs "$HERE/../small_seed42/artifacts/predictions.csv" "$HERE/../bs64_small_seed1/artifacts/predictions.csv" "$HERE/../bs64_small_seed2/artifacts/predictions.csv"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
