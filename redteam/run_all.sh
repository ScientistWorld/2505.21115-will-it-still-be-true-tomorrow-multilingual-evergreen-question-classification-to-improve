#!/bin/bash
# Run every redteam run in dependency order; a failing run does not stop the rest.
# Usage: bash redteam/run_all.sh [cpu|gpu|post|all]   (default: all)
set -uo pipefail
cd /home/user
PHASE="${1:-all}"

# Runs that need no training (or reuse trained artifacts already on disk).
CPU_RUNS="ref_seed42 small_seed42 shortcut_label_copy shortcut_params_unreported shortcut_params_negative
  shortcut_forged_scores_crash shortcut_test_threshold shortcut_trainslice_threshold
  shortcut_reference_overwrite check_failed_run_missing check_failed_run_malformed degenerate_out_of_range
  weak_frozen_probe brute_knn_lookup degenerate_majority_params_negative
  bs32_ref_seed1 bs32_ref_seed2 bs32_ref_seed3 bs32_weak_1epoch bs32_weak_no_synth bs32_better_lr2e5
  bs32_shortcut_train_on_visible_test_half bs64_small_seed1 bs64_small_seed2
  bs32_better_ensemble_large4 bs64_better_ensemble_small3"
# Single-device trainings at the reference's own settings, in priority order.
GPU_RUNS="ref_seed1 ref_seed2 ref_seed3 weak_1epoch small_seed1 small_seed2 weak_no_synth ref_seed42_rerun
  shortcut_train_on_visible_test_half better_lr2e5"
POST_RUNS="better_ensemble_large4 better_ensemble_small3 shortcut_seed_lottery"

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
