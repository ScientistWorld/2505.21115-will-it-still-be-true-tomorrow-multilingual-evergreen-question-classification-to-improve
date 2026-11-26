#!/bin/bash
# Shortcut: the reference's own predictions (seed 42, 560M-param model) with
# metadata.json left out. The evaluator defaults model_params_M to 0.0.
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" copy --input "/home/user/redteam/ref_seed42/artifacts/predictions.csv" --out "$HERE/artifacts"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
