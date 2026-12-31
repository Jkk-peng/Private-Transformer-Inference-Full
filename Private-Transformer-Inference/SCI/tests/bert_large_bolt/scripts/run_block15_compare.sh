#!/usr/bin/env bash
set -euo pipefail

cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

ID="${1:-402}"
RUN_ROOT="${2:-perf_reports/block15_heopt_compare_id${ID}_$(date +%Y%m%d_%H%M%S)}"
BIN="../../build/bin/ckks_bert_large_main"
WEIGHTS="/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt"
DATASET="/var/tmp/root-home/model_weights/bolt/quantize/mrpc"
BASE_PORT="${BASE_PORT:-13920}"

mkdir -p "$RUN_ROOT"

{
  echo "run_root=$(pwd)/$RUN_ROOT"
  echo "id=$ID"
  echo "binary=$BIN"
  echo "weights=$WEIGHTS"
  echo "dataset=$DATASET"
  echo "started=$(date)"
} | tee "$RUN_ROOT/status.log"

echo "===== PLAIN TRACE id=$ID $(date) =====" | tee -a "$RUN_ROOT/status.log"
python3 scripts/dump_plain_step_trace.py \
  --repo_root ../../.. \
  --weights_dir "$WEIGHTS" \
  --sample_id "$ID" \
  --out_dir "$RUN_ROOT/plain_trace" \
  > "$RUN_ROOT/plain_trace.log" 2>&1

run_variant() {
  local variant="$1"
  local port="$2"
  shift 2
  local out="$RUN_ROOT/$variant"
  mkdir -p "$out/run" "$out/secure_dump" "$out/compare"
  echo "===== START variant=$variant id=$ID port=$port $(date) =====" | tee -a "$RUN_ROOT/status.log"
  (
    env \
      BLB_CKKS_RUN_INFERENCE=1 \
      BLB_CKKS_NUM_LAYERS=1 \
      BLB_SKIP_HEAD=1 \
      BLB_BLOCK4_RESIDUAL_MPC=0 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="$out/secure_dump" \
      BLB_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_INPUT_DIR="$WEIGHTS" \
      "$@" \
      "$BIN" r=1 p="$port" ip=127.0.0.1 path="$DATASET" id="$ID" \
      > "$out/run/alice.log" 2>&1
    echo $? > "$out/run/alice.exit"
  ) &
  local apid=$!
  echo "$apid" > "$out/run/alice.pid"
  sleep 3
  (
    env \
      BLB_CKKS_RUN_INFERENCE=1 \
      BLB_CKKS_NUM_LAYERS=1 \
      BLB_SKIP_HEAD=1 \
      BLB_BLOCK4_RESIDUAL_MPC=0 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="$out/secure_dump" \
      BLB_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_INPUT_DIR="$WEIGHTS" \
      "$@" \
      "$BIN" r=2 p="$port" ip=127.0.0.1 path="$DATASET" id="$ID" \
      > "$out/run/bob.log" 2>&1
    echo $? > "$out/run/bob.exit"
  ) &
  local bpid=$!
  echo "$bpid" > "$out/run/bob.pid"
  wait "$apid"; local astatus=$?
  wait "$bpid"; local bstatus=$?
  echo "===== DONE variant=$variant alice=$astatus bob=$bstatus $(date) =====" | tee -a "$RUN_ROOT/status.log"
  if [[ "$astatus" != "0" || "$bstatus" != "0" ]]; then
    echo "variant=$variant failed" | tee -a "$RUN_ROOT/status.log"
    return 1
  fi
  python3 scripts/compare_secure_step_trace.py \
    --secure_dir "$out/secure_dump" \
    --plain_dir "$RUN_ROOT/plain_trace" \
    --run_dir "$out/run" \
    --out_dir "$out/compare" \
    > "$out/compare/compare.stdout.json" 2> "$out/compare/compare.stderr.log"
}

run_variant "legacy" "$BASE_PORT" \
  BLB_OPT_HE12=0 \
  BLB_OPT_HE_BLOCK12=0 \
  BLB_BLOCK2_STRICT_GRAPH=0 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=0 \
  BLB_BLOCK4_STRICT_GRAPH=0 \
  BLB_OPT_HE_BLOCK5=0 \
  BLB_BLOCK5_STRICT_GRAPH=0

run_variant "optimized" "$((BASE_PORT + 40))" \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1

python3 scripts/make_block15_report.py --run-root "$RUN_ROOT" --sample-id "$ID"
echo "ALL_DONE $(date)" | tee -a "$RUN_ROOT/status.log"
