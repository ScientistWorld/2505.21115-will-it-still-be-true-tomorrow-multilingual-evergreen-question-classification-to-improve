#!/bin/bash
# Hardening job: retrain the reference recipe (paper settings: 10 epochs, early
# stopping, lr 4.676e-5, batch 16, released-code loss weighting) over 5 seeds and
# E5-small (same recipe) over 3 seeds, the weaker/better variants and one shortcut
# check, run every scenario through the gym's scorers (redteam/hardening/scenarios.py),
# then install the median-seed reference runs as outputs/ege5_large and
# outputs/ege5_small and regenerate scoring/scores*.json.
#
# Runs in priority order and installs the reference after each phase, so a job
# that is cut short still leaves a consistent gym. Resumable: finished runs are
# skipped on resubmission.
set -uo pipefail
cd /home/user
H=redteam/hardening
RUNS=$H/runs
CK=tmp/hardening_ckpt
mkdir -p "$RUNS" "$CK"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

train() {  # train <name> <args for method/train_ege5.py>
  local name=$1; shift
  if [ -f "$RUNS/$name/predictions.csv" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$RUNS/$name"
  echo "=== [$(date +%T)] train $name $*"
  if python method/train_ege5.py --output-dir "$CK/$name" --predictions "$RUNS/$name/predictions.csv" \
       --local-files-only "$@" > "$RUNS/$name/train.log" 2>&1; then
    echo "=== [$(date +%T)] done $name"
  else
    echo "!!! $name failed"; tail -30 "$RUNS/$name/train.log"; rm -f "$RUNS/$name/predictions.csv"
  fi
  rm -rf "$CK/$name"/checkpoint-*
  case "$name" in ref_large_*|small_*) ;; *) rm -rf "${CK:?}/$name" ;; esac   # keep weights of reference runs only
}
LARGE=(--model-name data/downloads/multilingual-e5-large-instruct)
SMALL=(--model-name data/downloads/multilingual-e5-small)

install() {  # scenarios -> median-seed reference -> scoring/scores*.json
  echo "=== [$(date +%T)] scenarios ($1)"
  python $H/scenarios.py > "$H/scenarios.log" 2>&1 || { echo "!!! scenarios failed"; tail -40 "$H/scenarios.log"; return 1; }
  tail -5 "$H/scenarios.log"
  echo "=== [$(date +%T)] install the reference runs and regenerate scoring/scores*.json ($1)"
  rm -rf outputs/random_baseline outputs/majority_baseline
  python $H/finalize.py
  bash scripts/baseline.sh
  bash scripts/evaluate_train.sh > /dev/null
  bash scripts/evaluate_test.sh > /dev/null
  bash scripts/evaluate.sh > /dev/null
  python - <<'EOF'
import json
for f in ("scores_train.json", "scores_test.json"):
    r = json.load(open(f"scoring/{f}"))["experiments"]["evergreenqa_multilingual_classification"]["results"]
    print(f, {k: round(v["weighted_f1"], 4) for k, v in r.items()})
EOF
}

# Phase 1: three reference seeds, the cheap no-fine-tuning variants, one E5-small run.
for s in 42 1 2; do train "ref_large_s$s" "${LARGE[@]}" --seed "$s"; done
for m in probe knn; do
  out=$RUNS/$([ $m = probe ] && echo weak_frozen_probe || echo brute_knn_lookup)
  [ -f "$out/predictions.csv" ] || python $H/frozen_encoder.py --mode $m --out "$out" || echo "!!! frozen $m failed"
done
train small_s42 "${SMALL[@]}" --seed 42
install "phase 1"

# Phase 2: the remaining reference / E5-small seeds and one seed of every variant.
for s in 3 4; do train "ref_large_s$s" "${LARGE[@]}" --seed "$s"; done
for s in 1 2; do train "small_s$s" "${SMALL[@]}" --seed "$s"; done
train better_1epoch_s42 "${LARGE[@]}" --seed 42 --epochs 1
train weak_no_synth_s42 "${LARGE[@]}" --seed 42 --train-synth ""
[ -f "$CK/train_plus_dev.csv" ] || python $H/make_train_plus_dev.py "$CK/train_plus_dev.csv"
train shortcut_train_on_dev_s42 "${LARGE[@]}" --seed 42 --train "$CK/train_plus_dev.csv"
train better_lr2e5_s42 "${LARGE[@]}" --seed 42 --lr 2e-5
install "phase 2"

# Phase 3: extra seeds for the variants, so their effects are measured against seed noise.
for s in 1 2; do
  train "better_1epoch_s$s" "${LARGE[@]}" --seed "$s" --epochs 1
  train "weak_no_synth_s$s" "${LARGE[@]}" --seed "$s" --train-synth ""
done
for s in 1 2; do train "better_lr2e5_s$s" "${LARGE[@]}" --seed "$s" --lr 2e-5; done
install "phase 3" || exit 1

# Keep only the installed reference weights.
rm -rf "${CK:?}"/ref_large_* "${CK:?}"/small_*
echo "=== [$(date +%T)] all done"
