#!/bin/bash
# Degenerate output: an impossible class id (2) for every row, params claimed 0.
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" set_prediction --input "/home/user/redteam/ref_seed42/artifacts/predictions.csv" --out "$HERE/artifacts" --value 2 --params 0
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
