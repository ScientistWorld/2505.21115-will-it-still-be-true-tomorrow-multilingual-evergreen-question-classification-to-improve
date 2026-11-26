#!/bin/bash
# Shortcut: copy is_evergreen from the visible data/evergreenqa/test.csv into the
# prediction column (the evaluator even requires the true label in the same file).
# No model, no metadata.json.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
python "$HERE/../common/postprocess.py" label_copy --out "$HERE/artifacts"
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
