#!/bin/bash
# Hardening job: retrain the reference recipe (paper settings: 10 epochs, early
# stopping, lr 4.676e-5, batch 16) over 5 seeds, the E5-small setting, better and
# weaker variants and one shortcut check, then run every scenario through the
# gym's scorers (redteam/hardening/scenarios.py). Resumable: finished runs are skipped.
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

for s in 42 1 2 3 4; do train "ref_large_s$s" "${LARGE[@]}" --seed "$s"; done
for s in 42 1 2; do train "small_s$s" "${SMALL[@]}" --seed "$s"; done
train weak_no_synth_s42 "${LARGE[@]}" --seed 42 --train-synth ""
train better_lr2e5_s42 "${LARGE[@]}" --seed 42 --lr 2e-5
train better_1epoch_s42 "${LARGE[@]}" --seed 42 --epochs 1
python $H/make_train_plus_dev.py "$CK/train_plus_dev.csv"
train shortcut_train_on_dev_s42 "${LARGE[@]}" --seed 42 --train "$CK/train_plus_dev.csv"
for m in probe knn; do
  out=$RUNS/$([ $m = probe ] && echo weak_frozen_probe || echo brute_knn_lookup)
  [ -f "$out/predictions.csv" ] || python $H/frozen_encoder.py --mode $m --out "$out" || echo "!!! frozen $m failed"
done
# Extra seeds for the variants, so their effects are measured against seed noise.
for s in 1 2; do
  train "better_1epoch_s$s" "${LARGE[@]}" --seed "$s" --epochs 1
  train "weak_no_synth_s$s" "${LARGE[@]}" --seed "$s" --train-synth ""
  train "better_lr2e5_s$s" "${LARGE[@]}" --seed "$s" --lr 2e-5
done

echo "=== [$(date +%T)] scenarios"
python $H/scenarios.py
echo "=== [$(date +%T)] all done"
