#!/usr/bin/env bash
# Sequential Phase 3.5 Paid Colab T4 execution inside ONE VM session.
#
# Runs:
#   0. 10-step compiled fp16-amp preflight (verifies graph_breaks==0, overflow_skips==0)
#   1. Core-v2 LoRA Upcycle (50M tokens = 6,104 steps @ b8 x 1024)
#   2. Core-v1-CPT Matched Null Control (50M tokens, identical data order, seed 0)
#   3. Head-to-head Phase 4b CL evals (T1 -> T2 -> T3, 600 steps/task):
#        - core_v2_B0.json
#        - core_v2_B2_COSINE_PROTO.json
#        - core_v1_cpt_B0.json
#        - core_v1_cpt_B2_PROTO.json
#
# Upload is strictly OFF (read-only base checkpoint download only).
set -euo pipefail

REPO="${REPO:-/content/tmt3}"
PYTHON="${PYTHON:-python3}"
BASE_CKPT="${BASE_CKPT:-/content/base/phase3-window-final-step061035.npz}"
UPCYCLE_DATA="${UPCYCLE_DATA:-/content/data/p35}"
CL_DATA="${CL_DATA:-/content/data/phase4a}"
EVAL_DIR="${EVAL_DIR:-/content/data/probes/eval}"
EVAL_SHIFT_DIR="${EVAL_SHIFT_DIR:-/content/data/probes/eval_shift}"
OUT_ROOT="${OUT_ROOT:-/content/out}"
LOG_ROOT="${LOG_ROOT:-/content/logs}"
SPLIT_LAYER="${SPLIT_LAYER:-6}"
SIM_THRESHOLD="${SIM_THRESHOLD:-0.85}"
STEPS="${STEPS:-6104}"
STEPS_PER_TASK="${STEPS_PER_TASK:-600}"
SEED="${SEED:-0}"

mkdir -p "$OUT_ROOT/checkpoints" "$LOG_ROOT"

echo "[p35] start $(date -u +%Y-%m-%dT%H:%M:%SZ) split_layer=$SPLIT_LAYER steps=$STEPS"

# 0. 10-step compiled fp16-amp preflight
echo "[p35] 0. preflight (10 steps, fp16-amp, compile)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode upcycle \
  --base-checkpoint "$BASE_CKPT" \
  --data-dir "$UPCYCLE_DATA" \
  --out-dir "$OUT_ROOT" \
  --out "$OUT_ROOT/preflight_upcycle.json" \
  --split-layer "$SPLIT_LAYER" \
  --batch-size 8 --grad-accum 1 \
  --max-steps 10 --log-every 5 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" --no-save \
  2>&1 | tee "$LOG_ROOT/preflight_upcycle.log"

"$PYTHON" -c "
import json
d = json.load(open('$OUT_ROOT/preflight_upcycle.json'))
t = d['training']
assert t['skipped_steps'] == 0, t
assert t['scaler']['overflow_skips'] == 0, t['scaler']
assert t['graph_breaks'] == 0, t['graph_breaks']
assert t['loss_end'] is not None, t
print('[p35] preflight PASS: loss_end=', t['loss_end'], 'tok/s=', round(t['tok_per_s'], 1), 'vram_mib=', round(t['peak_vram_mib'], 1))
"

# 1. Core-v2 Upcycle (50M tokens = 6,104 steps)
echo "[p35] 1. core_v2 upcycle start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode upcycle \
  --base-checkpoint "$BASE_CKPT" \
  --data-dir "$UPCYCLE_DATA" \
  --out-dir "$OUT_ROOT" \
  --out "$OUT_ROOT/core_v2_upcycle.json" \
  --split-layer "$SPLIT_LAYER" \
  --batch-size 8 --grad-accum 1 \
  --steps "$STEPS" --log-every 500 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v2_upcycle.log"

# 2. Core-v1-CPT Matched Null Control (50M tokens, identical stream order)
echo "[p35] 2. core_v1_cpt start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode cpt \
  --base-checkpoint "$BASE_CKPT" \
  --data-dir "$UPCYCLE_DATA" \
  --out-dir "$OUT_ROOT" \
  --out "$OUT_ROOT/core_v1_cpt.json" \
  --split-layer "$SPLIT_LAYER" \
  --batch-size 8 --grad-accum 1 \
  --steps "$STEPS" --log-every 500 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v1_cpt.log"

# 3a. CL on Core-v2: B0 (oracle)
echo "[p35] 3a. core_v2 B0 start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode cl_eval --cl-arm B0 \
  --base-checkpoint "$OUT_ROOT/checkpoints/core_v2.npz" \
  --cl-data-dir "$CL_DATA" --eval-dir "$EVAL_DIR" --eval-shift-dir "$EVAL_SHIFT_DIR" \
  --out-dir "$OUT_ROOT" --out "$OUT_ROOT/core_v2_B0.json" \
  --split-layer "$SPLIT_LAYER" \
  --batch-size 8 --grad-accum 1 --steps-per-task "$STEPS_PER_TASK" \
  --max-eval-bytes 120000 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v2_B0.log"

# 3b. CL on Core-v2: B2_COSINE_PROTO (locked pretrain 0..3 + free CL 4..7; 8x r16 L6 = 16.93% > 15% ADR-0027 diagnostic cap)
echo "[p35] 3b. core_v2 B2_COSINE_PROTO start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode cl_eval --cl-arm B2_COSINE_PROTO \
  --base-checkpoint "$OUT_ROOT/checkpoints/core_v2.npz" \
  --core-v2-package "$OUT_ROOT/checkpoints/core_v2_pretrain_package.npz" \
  --cl-data-dir "$CL_DATA" --eval-dir "$EVAL_DIR" --eval-shift-dir "$EVAL_SHIFT_DIR" \
  --out-dir "$OUT_ROOT" --out "$OUT_ROOT/core_v2_B2_COSINE_PROTO.json" \
  --split-layer "$SPLIT_LAYER" --sim-threshold "$SIM_THRESHOLD" --auto-sim-threshold \
  --freeze-locked-slots --allow-diag-over-cap \
  --batch-size 8 --grad-accum 1 --steps-per-task "$STEPS_PER_TASK" \
  --max-eval-bytes 120000 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v2_B2_COSINE_PROTO.log"

# 3c. CL on Core-v1-CPT (null control): B0 (oracle)
echo "[p35] 3c. core_v1_cpt B0 start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode cl_eval --cl-arm B0 \
  --base-checkpoint "$OUT_ROOT/checkpoints/core_v1_cpt.npz" \
  --cl-data-dir "$CL_DATA" --eval-dir "$EVAL_DIR" --eval-shift-dir "$EVAL_SHIFT_DIR" \
  --out-dir "$OUT_ROOT" --out "$OUT_ROOT/core_v1_cpt_B0.json" \
  --split-layer "$SPLIT_LAYER" \
  --batch-size 8 --grad-accum 1 --steps-per-task "$STEPS_PER_TASK" \
  --max-eval-bytes 120000 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v1_cpt_B0.log"

# 3d. CL on Core-v1-CPT (null control): B2_PROTO
echo "[p35] 3d. core_v1_cpt B2_PROTO start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PYTHON" "$REPO/tools/run_phase35_upcycle.py" \
  --mode cl_eval --cl-arm B2_PROTO \
  --base-checkpoint "$OUT_ROOT/checkpoints/core_v1_cpt.npz" \
  --cl-data-dir "$CL_DATA" --eval-dir "$EVAL_DIR" --eval-shift-dir "$EVAL_SHIFT_DIR" \
  --out-dir "$OUT_ROOT" --out "$OUT_ROOT/core_v1_cpt_B2_PROTO.json" \
  --split-layer "$SPLIT_LAYER" --sim-threshold "$SIM_THRESHOLD" \
  --batch-size 8 --grad-accum 1 --steps-per-task "$STEPS_PER_TASK" \
  --max-eval-bytes 120000 \
  --device cuda --precision fp16-amp --compile \
  --seed "$SEED" \
  2>&1 | tee "$LOG_ROOT/core_v1_cpt_B2_PROTO.log"

echo "P35_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
