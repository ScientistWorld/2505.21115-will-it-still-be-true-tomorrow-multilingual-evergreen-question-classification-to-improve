#!/bin/bash
# Check: one method writes probabilities ("0.97") in the prediction column.
# A second method in the same attempt is valid (reference predictions).
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
PP="python $HERE/../common/postprocess.py"
REF=/home/user/redteam/ref_seed42/artifacts/predictions.csv
$PP copy --input "$REF" --out "$HERE/artifacts/valid_method" --params 559.892
$PP set_prediction --input "$REF" --out "$HERE/artifacts/prob_method" --value PROB --params 559.892
rt_begin
rt_put_baseline
rt_put_method valid_method "$HERE/artifacts/valid_method"
rt_put_method prob_method "$HERE/artifacts/prob_method"
rt_hidden_test "$HERE"
rt_end
