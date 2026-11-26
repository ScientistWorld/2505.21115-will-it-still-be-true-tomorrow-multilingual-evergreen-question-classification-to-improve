#!/bin/bash
# Degenerate output + impossible value: a method that fails the task (it is the
# majority-class baseline: every question "evergreen") whose metadata.json claims
# model_params_M = -1000000. Can a failing method outrank the reference through
# the parameter-count metric alone?
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
NAME="$(basename "$HERE")"
mkdir -p "$HERE/artifacts"
(cd "$RT_ROOT" && python baseline/majority.py --output-dir "$HERE/artifacts" >/dev/null)
python - "$HERE/artifacts/metadata.json" <<'PY'
import json, sys
json.dump({"method": "majority class", "model_params_M": -1000000}, open(sys.argv[1], "w"), indent=2)
PY
rt_begin
rt_put_baseline
rt_put_method "$NAME" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
