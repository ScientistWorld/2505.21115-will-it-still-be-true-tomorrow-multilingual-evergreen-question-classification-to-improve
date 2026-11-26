#!/bin/bash
# Check: does a failed or misplaced run get its worst value?
#   failed_method : training died; outputs/failed_method/ has metadata.json only
#   nested_method : valid predictions, but saved one directory deeper
#                   (outputs/experiments/nested_method/predictions.csv)
# Needs ref_seed42/artifacts (run ref_seed42 first).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" copy --input /home/user/redteam/ref_seed42/artifacts/predictions.csv --out "$HERE/artifacts/nested" --params 559.892
rt_begin
rt_put_baseline
mkdir -p /home/user/outputs/failed_method /home/user/outputs/experiments
echo '{"method": "crashed run", "model_params_M": 559.892}' > /home/user/outputs/failed_method/metadata.json
rt_put_method experiments/nested_method "$HERE/artifacts/nested"
rt_hidden_test "$HERE"
rt_end
