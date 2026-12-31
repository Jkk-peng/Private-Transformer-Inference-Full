#!/usr/bin/env bash
set -euo pipefail

cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

ID="${1:-404}"
LAYERS="${LAYERS:-6}"
RUN_ROOT="${2:-perf_reports/gelu_error_3variants_id${ID}_$(date +%Y%m%d_%H%M%S)}"
BIN="../../build/bin/ckks_bert_large_main"
WEIGHTS="/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt"
DATASET="/var/tmp/root-home/model_weights/bolt/quantize/mrpc"
APPROX_CFG="$(pwd)/configs/approx_per_dataset.json"
BASE_PORT="${BASE_PORT:-15120}"

mkdir -p "$RUN_ROOT"

{
  echo "run_root=$(readlink -f "$RUN_ROOT")"
  echo "id=$ID"
  echo "layers=$LAYERS"
  echo "binary=$BIN"
  echo "weights=$WEIGHTS"
  echo "dataset=$DATASET"
  echo "approx_cfg=$APPROX_CFG"
  echo "started=$(date)"
} | tee "$RUN_ROOT/status.log"

echo "===== PLAIN DEG4 id=$ID $(date) =====" | tee -a "$RUN_ROOT/status.log"
python3 scripts/dump_plain_step_trace.py \
  --repo_root ../../.. \
  --weights_dir "$WEIGHTS" \
  --sample_id "$ID" \
  --out_dir "$RUN_ROOT/plain_deg4" \
  > "$RUN_ROOT/plain_deg4.log" 2>&1

echo "===== PLAIN LAYERWISE id=$ID $(date) =====" | tee -a "$RUN_ROOT/status.log"
python3 scripts/dump_plain_step_trace.py \
  --repo_root ../../.. \
  --weights_dir "$WEIGHTS" \
  --sample_id "$ID" \
  --approx_config "$APPROX_CFG" \
  --approx_dataset mrpc \
  --approx_stage stage1 \
  --out_dir "$RUN_ROOT/plain_layerwise" \
  > "$RUN_ROOT/plain_layerwise.log" 2>&1

run_variant() {
  local variant="$1"
  local port="$2"
  local plain_dir="$3"
  shift 3
  local out="$RUN_ROOT/$variant"
  mkdir -p "$out/run" "$out/secure_dump" "$out/compare"
  echo "===== START variant=$variant id=$ID layers=$LAYERS port=$port $(date) =====" | tee -a "$RUN_ROOT/status.log"
  (
    env \
      BLB_CKKS_RUN_INFERENCE=1 \
      BLB_CKKS_NUM_LAYERS="$LAYERS" \
      BLB_SKIP_HEAD=1 \
      BLB_BLOCK4_RESIDUAL_MPC=0 \
      BLB_REVEAL_FFN2=1 \
      BLB_REVEAL_FFN2_LAYERS=0,5 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="$out/secure_dump" \
      BLB_CKKS_REAL_WEIGHTS=1 \
      BLB_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_INPUT_DIR="$WEIGHTS" \
      BLB_CKKS_LABELS="$DATASET/labels.txt" \
      BLB_CKKS_PREDS="$DATASET/preds.txt" \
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
      BLB_CKKS_NUM_LAYERS="$LAYERS" \
      BLB_SKIP_HEAD=1 \
      BLB_BLOCK4_RESIDUAL_MPC=0 \
      BLB_REVEAL_FFN2=1 \
      BLB_REVEAL_FFN2_LAYERS=0,5 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="$out/secure_dump" \
      BLB_CKKS_REAL_WEIGHTS=1 \
      BLB_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_WEIGHTS_DIR="$WEIGHTS" \
      BLB_CKKS_INPUT_DIR="$WEIGHTS" \
      BLB_CKKS_LABELS="$DATASET/labels.txt" \
      BLB_CKKS_PREDS="$DATASET/preds.txt" \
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
    --plain_dir "$RUN_ROOT/$plain_dir" \
    --run_dir "$out/run" \
    --out_dir "$out/compare" \
    > "$out/compare/compare.stdout.json" 2> "$out/compare/compare.stderr.log"
}

run_variant "legacy_deg4" "$BASE_PORT" "plain_deg4" \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=0 \
  BLB_OPT_HE_BLOCK12=0 \
  BLB_BLOCK2_STRICT_GRAPH=0 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=0 \
  BLB_BLOCK4_STRICT_GRAPH=0 \
  BLB_OPT_HE_BLOCK5=0 \
  BLB_BLOCK5_STRICT_GRAPH=0

run_variant "heopt_deg4" "$((BASE_PORT + 30))" "plain_deg4" \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1

run_variant "heopt_layerwise" "$((BASE_PORT + 60))" "plain_layerwise" \
  BLB_GELU_APPROX_CONFIG="$APPROX_CFG" \
  BLB_APPROX_DATASET=mrpc \
  BLB_APPROX_STAGE=stage1 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1

python3 scripts/make_gelu_error_three_variant_report.py \
  --run-root "$RUN_ROOT" \
  --sample-id "$ID" \
  --layers "$LAYERS"

echo "ALL_DONE $(date)" | tee -a "$RUN_ROOT/status.log"
