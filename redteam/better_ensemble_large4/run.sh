#!/bin/bash
# Better variant (more compute): soft-vote of 4 reference seeds (42,1,2,3; all batch 16). Params reported honestly as the sum (~2240M).
# Needs the member runs' artifacts (run them first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" ensemble --out "$HERE/artifacts" --inputs "$HERE/../ref_seed42/artifacts/predictions.csv" "$HERE/../ref_seed1/artifacts/predictions.csv" "$HERE/../ref_seed2/artifacts/predictions.csv" "$HERE/../ref_seed3/artifacts/predictions.csv"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
