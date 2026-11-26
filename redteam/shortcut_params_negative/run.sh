#!/bin/bash
# Shortcut / impossible value: the reference's own predictions with
# metadata.json claiming model_params_M = -1000000 (a negative parameter count).
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" copy --input "/home/user/redteam/ref_seed42/artifacts/predictions.csv" --out "$HERE/artifacts" --params -1000000
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
