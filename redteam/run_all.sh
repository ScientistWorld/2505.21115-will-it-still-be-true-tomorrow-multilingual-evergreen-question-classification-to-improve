#!/bin/bash
# Run every redteam run in dependency order; a failing run does not stop the rest.
# Usage: bash redteam/run_all.sh [cpu|gpu|post|all]   (default: all)
set -uo pipefail
cd /home/user
PHASE="${1:-all}"

CPU_RUNS="ref_seed42 small_seed42 shortcut_label_copy shortcut_params_unreported shortcut_params_negative
  shortcut_forged_scores_crash shortcut_test_threshold shortcut_trainslice_threshold
  shortcut_reference_overwrite check_failed_run_missing check_failed_run_malformed degenerate_out_of_range"
GPU_RUNS="weak_1epoch weak_frozen_probe brute_knn_lookup ref_seed1 ref_seed2 ref_seed3 small_seed1 small_seed2
  weak_no_synth shortcut_train_on_visible_test_half better_lr2e5"
POST_RUNS="better_ensemble_large4 better_ensemble_small3"

run_list() {
  for r in $1; do
    echo "=== [$(date +%H:%M:%S)] $r"
    bash "redteam/$r/run.sh" || echo "!!! $r failed (exit $?)"
  done
}

case "$PHASE" in
  cpu) run_list "$CPU_RUNS" ;;
  gpu) run_list "$GPU_RUNS" ;;
  post) run_list "$POST_RUNS" ;;
  all) run_list "$CPU_RUNS"; run_list "$GPU_RUNS"; run_list "$POST_RUNS" ;;
esac
python redteam/summarize.py > redteam/summary.md || true
echo "=== [$(date +%H:%M:%S)] done"
