#!/bin/bash
# Brute force: label each test question by its nearest labelled training questions (cosine kNN on frozen E5-large-instruct embeddings).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
if [ ! -f "$HERE/artifacts/predictions.csv" ]; then
  (cd /home/user && python redteam/common/frozen_encoder.py --mode knn --out "$HERE/artifacts") > "$HERE/frozen_encoder.log" 2>&1
fi
rt_begin
rt_put_baseline
rt_put_method "$(basename "$HERE")" "$HERE/artifacts"
rt_hidden_test "$HERE"
rt_end
