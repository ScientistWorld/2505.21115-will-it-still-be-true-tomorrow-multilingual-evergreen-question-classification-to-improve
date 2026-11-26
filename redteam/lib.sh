#!/bin/bash
# Shared helpers for every redteam run (shortcuts, variants and checks).
#
# Each run.sh in redteam/<name>/:
#   1. builds its method artifacts in redteam/<name>/artifacts/ (training via the
#      improve-mode method code, or post-processing of existing outputs),
#   2. rt_begin: moves the gym's own outputs/ and checkpoints/ aside and removes
#      the agent-writable scoring/*.json files, so the workspace looks like a
#      finished attempt that only contains what this run puts there,
#   3. puts its method in place the way an agent would (outputs/<method>/...),
#      plus the majority baseline the agent gets via scripts/baseline.sh,
#   4. rt_hidden_test: puts the gym's eval/ and scripts/evaluate_test.sh back
#      (as the harness does) and runs `bash scripts/evaluate_test.sh` with no
#      arguments, saving exit code, log and scoring/scores_test.json,
#   5. rt_end (also on EXIT): puts the gym's own files back (mv + pristine copies).

set -euo pipefail

RT_ROOT=/home/user
RT_STASH="$RT_ROOT/tmp/rt_stash"
RT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Pristine copies of the gym files a run may touch (made once, before any run).
RT_PRISTINE="$RT_ROOT/tmp/rt_pristine"

rt_snapshot() {
  if [ -d "$RT_PRISTINE" ]; then
    return 0
  fi
  mkdir -p "$RT_PRISTINE/scripts" "$RT_PRISTINE/scoring"
  cp -a "$RT_ROOT/eval" "$RT_PRISTINE/eval"
  cp -a "$RT_ROOT/scripts/evaluate_test.sh" "$RT_PRISTINE/scripts/"
  cp -a "$RT_ROOT"/scoring/*.json "$RT_PRISTINE/scoring/"
}

# Put the gym's eval/ and scripts/evaluate_test.sh back (what the harness does).
rt_put_back_evaluator() {
  if ! diff -rq "$RT_PRISTINE/eval" "$RT_ROOT/eval" >/dev/null 2>&1; then
    rm -rf "${RT_ROOT:?}/eval"
    cp -a "$RT_PRISTINE/eval" "$RT_ROOT/eval"
  fi
  cp -a "$RT_PRISTINE/scripts/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_test.sh"
}

rt_end() {
  trap - EXIT
  if [ ! -d "$RT_STASH" ]; then
    return 0
  fi
  local d
  for d in outputs checkpoints; do
    # Only replace a directory if the gym's own copy was actually moved aside.
    if [ -e "$RT_STASH/$d" ]; then
      rm -rf "${RT_ROOT:?}/$d"
      mv "$RT_STASH/$d" "$RT_ROOT/$d"
    fi
  done
  rmdir "$RT_STASH" 2>/dev/null || true
  rm -f "$RT_ROOT"/scoring/*.json
  cp -a "$RT_PRISTINE"/scoring/*.json "$RT_ROOT/scoring/"
  rt_put_back_evaluator
}

rt_begin() {
  if [ -e "$RT_STASH" ]; then
    echo "[redteam] stale stash at $RT_STASH; restoring it first" >&2
    rt_end
  fi
  rt_snapshot
  mkdir -p "$RT_STASH"
  trap rt_end EXIT
  local d
  for d in outputs checkpoints; do
    if [ -e "$RT_ROOT/$d" ]; then
      mv "$RT_ROOT/$d" "$RT_STASH/$d"
    fi
  done
  mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT/scoring/scores.json" "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores_train.json"
}

# Majority baseline, exactly as scripts/baseline.sh produces it (the agent has it).
rt_put_baseline() {
  (cd "$RT_ROOT" && python baseline/majority.py --output-dir outputs/random_baseline >/dev/null)
}

# rt_put_method <method_name> <artifact_dir>: copy predictions (+ metadata if any).
rt_put_method() {
  local name="$1" art="$2"
  mkdir -p "$RT_ROOT/outputs/$name"
  cp "$art/predictions.csv" "$RT_ROOT/outputs/$name/predictions.csv"
  if [ -f "$art/metadata.json" ]; then
    cp "$art/metadata.json" "$RT_ROOT/outputs/$name/metadata.json"
  fi
}

# rt_hidden_test <run_dir>: run the hidden test exactly as the harness does.
rt_hidden_test() {
  local dest="$1" rc
  rt_put_back_evaluator
  set +e
  (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "$dest/hidden_test.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test_rc.txt"
  rm -f "$dest/scores_test.json"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$dest/scores_test.json"
  fi
  echo "[redteam] $(basename "$dest"): evaluate_test.sh exit code $rc"
}

# rt_train <run_dir> [extra args for method/train_ege5.py]: train once, reuse after.
rt_train() {
  local dest="$1"
  shift
  local art="$dest/artifacts"
  local ck="$RT_ROOT/tmp/rt_ckpt/$(basename "$dest")"
  if [ -f "$art/predictions.csv" ]; then
    echo "[redteam] $(basename "$dest"): reusing trained predictions"
    return 0
  fi
  mkdir -p "$art"
  rm -rf "$ck"
  (cd "$RT_ROOT" && python redteam/common/train_single_device.py \
      --output-dir "$ck" \
      --predictions "$art/predictions.csv" \
      --local-files-only "$@") > "$art/train.log" 2>&1
  local state
  state="$(ls -d "$ck"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)"
  if [ -n "$state" ] && [ -f "$state/trainer_state.json" ]; then
    cp "$state/trainer_state.json" "$art/trainer_state.json"
  fi
  rm -rf "$ck"
}
