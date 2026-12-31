#!/usr/bin/env bash
set -euo pipefail

cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

ID="${1:-403}"
RUN_ROOT="${2:-perf_reports/block15_block4_fix_opt_id${ID}_$(date +%Y%m%d_%H%M%S)}"
BIN="/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main"
WEIGHTS="/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt"
DATASET="/var/tmp/root-home/model_weights/bolt/quantize/mrpc"
PORT="${BASE_PORT:-14040}"

mkdir -p "$RUN_ROOT/plain_trace" "$RUN_ROOT/optimized/run" "$RUN_ROOT/optimized/secure_dump" "$RUN_ROOT/optimized/compare"
{
  echo "run_root=$(readlink -f "$RUN_ROOT")"
  echo "id=$ID"
  echo "started=$(date)"
} | tee "$RUN_ROOT/status.log"

python3 scripts/dump_plain_step_trace.py \
  --repo_root ../../.. \
  --weights_dir "$WEIGHTS" \
  --sample_id "$ID" \
  --out_dir "$RUN_ROOT/plain_trace" \
  > "$RUN_ROOT/plain_trace.log" 2>&1

(
  cd "$RUN_ROOT/optimized/run"
  env \
    BLB_CKKS_RUN_INFERENCE=1 \
    BLB_CKKS_NUM_LAYERS=1 \
    BLB_SKIP_HEAD=1 \
    BLB_BLOCK4_RESIDUAL_MPC=0 \
    BLB_CKKS_REAL_WEIGHTS=1 \
    BLB_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_INPUT_DIR="$WEIGHTS" \
    BLB_CKKS_LABELS="$DATASET/labels.txt" \
    BLB_CKKS_PREDS="$DATASET/preds.txt" \
    BLB_CKKS_DEBUG_REVEAL=1 \
    BLB_CKKS_REVEAL_ONLY_TAG=OUT \
    BLB_CKKS_DEBUG_DUMP_DIR="../../optimized/secure_dump" \
    BLB_CKKS_DEBUG_DUMP_TAG=OUT \
    BLB_OPT_HE12=1 \
    BLB_OPT_HE_BLOCK12=1 \
    BLB_BLOCK2_STRICT_GRAPH=1 \
    BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
    BLB_BLOCK4_STRICT_GRAPH=1 \
    BLB_OPT_HE_BLOCK5=1 \
    BLB_BLOCK5_STRICT_GRAPH=1 \
    "$BIN" r=1 p="$PORT" ip=127.0.0.1 path="$DATASET" id="$ID" \
    > alice.log 2>&1 &
  alice_pid=$!
  sleep 3
  env \
    BLB_CKKS_RUN_INFERENCE=1 \
    BLB_CKKS_NUM_LAYERS=1 \
    BLB_SKIP_HEAD=1 \
    BLB_BLOCK4_RESIDUAL_MPC=0 \
    BLB_CKKS_REAL_WEIGHTS=1 \
    BLB_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_INPUT_DIR="$WEIGHTS" \
    BLB_CKKS_LABELS="$DATASET/labels.txt" \
    BLB_CKKS_PREDS="$DATASET/preds.txt" \
    BLB_CKKS_DEBUG_REVEAL=1 \
    BLB_CKKS_REVEAL_ONLY_TAG=OUT \
    BLB_CKKS_DEBUG_DUMP_DIR="../../optimized/secure_dump" \
    BLB_CKKS_DEBUG_DUMP_TAG=OUT \
    BLB_OPT_HE12=1 \
    BLB_OPT_HE_BLOCK12=1 \
    BLB_BLOCK2_STRICT_GRAPH=1 \
    BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
    BLB_BLOCK4_STRICT_GRAPH=1 \
    BLB_OPT_HE_BLOCK5=1 \
    BLB_BLOCK5_STRICT_GRAPH=1 \
    "$BIN" r=2 p="$PORT" ip=127.0.0.1 path="$DATASET" id="$ID" \
    > bob.log 2>&1 &
  bob_pid=$!
  wait "$alice_pid"; alice_status=$?
  wait "$bob_pid"; bob_status=$?
  echo "alice=$alice_status bob=$bob_status" > status.txt
  exit $((alice_status || bob_status))
)

python3 scripts/compare_secure_step_trace.py \
  --secure_dir "$RUN_ROOT/optimized/secure_dump" \
  --plain_dir "$RUN_ROOT/plain_trace" \
  --run_dir "$RUN_ROOT/optimized/run" \
  --out_dir "$RUN_ROOT/optimized/compare" \
  > "$RUN_ROOT/optimized/compare/compare.stdout.json" \
  2> "$RUN_ROOT/optimized/compare/compare.stderr.log"

echo "ALL_DONE $(date)" | tee -a "$RUN_ROOT/status.log"
