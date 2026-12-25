#!/usr/bin/env bash
# phase4b_t4_run.sh - one-command Phase 4b T4 pilot (B0 -> B1 -> B2 -> B3, seed 0).
#
# Stages nothing: the repo is expected to be cloned on the VM already (default
# /content/tmt3) with the Phase 4a data and probes under /content/data.
# Runs the arms sequentially, one log per arm, and prints ALL_DONE only when
# every arm exited 0.
#
# Usage on a T4 box:
#   bash tools/phase4b_t4_run.sh
#
# Overridable environment (defaults are the Phase 4b T4 config):
#   REPO, PYTHON, DATA_DIR, EVAL_DIR, EVAL_SHIFT_DIR, BASE_CHECKPOINT, SEED,
#   RUN_ROOT, OUT_ROOT, LOG_ROOT, ARMS, SKIP_PREFLIGHT, UPLOAD
#
# HF upload is OFF by default: the --upload line below is commented out and
# UPLOAD=1 is the only way to add it back (see the runner's upload guard).
set -u -o pipefail

REPO="${REPO:-/content/tmt3}"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-/content/data/phase4a}"
EVAL_DIR="${EVAL_DIR:-/content/data/probes/eval}"
EVAL_SHIFT_DIR="${EVAL_SHIFT_DIR:-/content/data/probes/eval_shift}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-phase3-window-final-step061035}"
SEED="${SEED:-0}"
RUN_ROOT="${RUN_ROOT:-/content/runs}"
OUT_ROOT="${OUT_ROOT:-/content/out}"
LOG_ROOT="${LOG_ROOT:-/content/logs}"
ARMS="${ARMS:-B0 B1 B2 B3}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"

mkdir -p "$RUN_ROOT" "$OUT_ROOT" "$LOG_ROOT"

# Matched Phase 4b budget: b8 x accum 1 x 1024 = 8,192 tokens/step,
# 600 steps/task x 3 tasks = 1,800 steps = 14,745,600 tokens.  reset_optimizer
# is pinned per arm in the runner's arm table (a fresh AdamW, no Phase 3
# moments); there is no --reset-optimizer CLI flag.
COMMON_ARGS=(
  --seed "$SEED"
  --device cuda
  --precision fp16-amp
  --compile
  --batch-size 8
  --grad-accum 1
  --steps-per-task 600
  --max-eval-bytes 120000
  --base-checkpoint "$BASE_CHECKPOINT"
  --data-dir "$DATA_DIR"
  --eval-dir "$EVAL_DIR"
  --eval-shift-dir "$EVAL_SHIFT_DIR"
)

UPLOAD_ARGS=()
if [ "${UPLOAD:-0}" = "1" ]; then
  UPLOAD_ARGS+=(--upload)
fi

# 0. compile + window fast-path check before spending any GPU time.
if [ "$SKIP_PREFLIGHT" != "1" ]; then
  echo "[t4] preflight start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if ! "$PYTHON" "$REPO/tools/phase4b_t4_preflight.py" --device cuda \
      2>&1 | tee "$LOG_ROOT/preflight.log"; then
    echo "[t4] PREFLIGHT FAILED - refusing to launch the arms" >&2
    exit 1
  fi
  echo "[t4] preflight ok $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi

# 1. the four arms, sequentially.
for ARM in $ARMS; do
  mkdir -p "$RUN_ROOT/$ARM"
  echo "[t4] $ARM start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PYTHON" "$REPO/tools/run_phase4b_moe.py" \
    --arm "$ARM" \
    "${COMMON_ARGS[@]}" \
    --run-dir "$RUN_ROOT/$ARM" \
    --out "$OUT_ROOT/$ARM.json" \
    "${UPLOAD_ARGS[@]}" \
    2>&1 | tee "$LOG_ROOT/$ARM.log"
  #   --upload   # OFF by default; UPLOAD=1 re-enables the guarded HF upload
  STATUS=${PIPESTATUS[0]}
  if [ "$STATUS" -ne 0 ]; then
    echo "[t4] $ARM FAILED (exit $STATUS) - stopping; see $LOG_ROOT/$ARM.log" >&2
    exit "$STATUS"
  fi
  echo "[t4] $ARM done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
done

echo ALL_DONE
