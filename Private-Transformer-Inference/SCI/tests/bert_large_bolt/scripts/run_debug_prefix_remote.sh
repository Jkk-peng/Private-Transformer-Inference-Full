#!/usr/bin/env bash
set -euo pipefail

cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

ID="${1:-390}"
LAYERS="${2:-1}"
VARIANT="${3:-heopt_layerwise}"
BASE_ROOT="${4:-perf_reports/e2e_debug_id${ID}_${VARIANT}_L${LAYERS}_$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT:-23120}"

BIN="../../build/bin/ckks_bert_large_main"
WEIGHTS="/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt"
DATASET="/var/tmp/root-home/model_weights/bolt/quantize/mrpc"
APPROX_CFG="$(pwd)/configs/approx_per_dataset.json"
PLAIN_ROOT="perf_reports/e2e_three_variants_id390_20260524_full"

if [[ "$VARIANT" == *layerwise* ]]; then
  PLAIN_DIR="$PLAIN_ROOT/plain_layerwise"
else
  PLAIN_DIR="$PLAIN_ROOT/plain_deg4"
fi

OUT="$BASE_ROOT/$VARIANT"
mkdir -p "$OUT/run" "$OUT/secure_dump" "$BASE_ROOT/compare"
echo "$BASE_ROOT" > /tmp/blb_latest_prefix_debug

common_env=(
  BLB_CKKS_RUN_INFERENCE=1
  BLB_CKKS_NUM_LAYERS="$LAYERS"
  BLB_BLOCK4_RESIDUAL_MPC=0
  BLB_CKKS_REAL_WEIGHTS=1
  BLB_WEIGHTS_DIR="$WEIGHTS"
  BLB_CKKS_WEIGHTS_DIR="$WEIGHTS"
  BLB_CKKS_INPUT_DIR="$WEIGHTS"
  BLB_CKKS_LABELS="$WEIGHTS/labels.txt"
  BLB_CKKS_PREDS="$WEIGHTS/preds.txt"
  BLB_CKKS_DEBUG_DUMP=1
  BLB_CKKS_DEBUG_DUMP_DIR="$OUT/secure_dump"
  BLB_CKKS2MPC_STAGE_TIMING=1
  BLB_EWMUL_SCALE_TRACE=1
  BLB_DISABLE_HALF_PACK=1
  BLB_LOCAL_THREADS="${BLB_LOCAL_THREADS:-20}"
  BLB_MPC_THREADS="${BLB_MPC_THREADS:-20}"
  BLB_CONVERSION_THREADS="${BLB_CONVERSION_THREADS:-20}"
  BLB_HE_CORE_THREADS="${BLB_HE_CORE_THREADS:-20}"
  BLB_BLOCK4_PREP_THREADS="${BLB_BLOCK4_PREP_THREADS:-20}"
  BLB_BLOCK4_PRODUCT_THREADS="${BLB_BLOCK4_PRODUCT_THREADS:-20}"
  BLB_BLOCK5_GELU_HE_THREADS="${BLB_BLOCK5_GELU_HE_THREADS:-20}"
  BLB_BLOCK2_QK_PRODUCT_THREADS="${BLB_BLOCK2_QK_PRODUCT_THREADS:-8}"
  BLB_HE_CORE_MAX_THREADS="${BLB_HE_CORE_MAX_THREADS:-64}"
  BLB_BLOCK2_CKKS2MPC_MERGE_OUTPUTS=0
  BLB_BLOCK5_CKKS2MPC_MERGE_GELU_BRANCHES=0
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-20}"
)

if [[ "$VARIANT" == *layerwise* ]]; then
  common_env+=(
    BLB_GELU_APPROX_CONFIG="$APPROX_CFG"
    BLB_APPROX_DATASET=mrpc
    BLB_APPROX_STAGE=stage1
  )
else
  common_env+=(BLB_GELU_DEGREE=4)
fi

if [[ "$VARIANT" == heopt* ]]; then
  common_env+=(
    BLB_OPT_HE12=1
    BLB_OPT_HE_BLOCK12=1
    BLB_BLOCK2_STRICT_GRAPH=1
    BLB_SOFTMAX_OPT_SCALE_PLAN=1
    BLB_BLOCK4_STRICT_GRAPH=1
    BLB_OPT_HE_BLOCK5=1
    BLB_BLOCK5_STRICT_GRAPH=1
  )
else
  common_env+=(
    BLB_OPT_HE12=0
    BLB_OPT_HE_BLOCK12=0
    BLB_BLOCK2_STRICT_GRAPH=0
    BLB_SOFTMAX_OPT_SCALE_PLAN=0
    BLB_BLOCK4_STRICT_GRAPH=0
    BLB_OPT_HE_BLOCK5=0
    BLB_BLOCK5_STRICT_GRAPH=0
  )
fi

{
  echo "run_root=$BASE_ROOT"
  echo "variant=$VARIANT"
  echo "id=$ID"
  echo "layers=$LAYERS"
  echo "port=$PORT"
  echo "plain_dir=$PLAIN_DIR"
  echo "started=$(date)"
} | tee "$BASE_ROOT/status.log"

env "${common_env[@]}" "$BIN" \
  r=1 p="$PORT" ip=127.0.0.1 path="$DATASET" id="$ID" nt="${BLB_MPC_THREADS:-20}" \
  > "$OUT/run/alice.log" 2> "$OUT/run/alice.err" &
apid=$!
echo "$apid" > "$OUT/run/alice.pid"
sleep 3
env "${common_env[@]}" "$BIN" \
  r=2 p="$PORT" ip=127.0.0.1 path="$DATASET" id="$ID" nt="${BLB_MPC_THREADS:-20}" \
  > "$OUT/run/bob.log" 2> "$OUT/run/bob.err" &
bpid=$!
echo "$bpid" > "$OUT/run/bob.pid"

set +e
wait "$apid"
astatus=$?
wait "$bpid"
bstatus=$?
set -e

echo "done alice=$astatus bob=$bstatus finished=$(date)" | tee -a "$BASE_ROOT/status.log"

if [[ "$astatus" != 0 || "$bstatus" != 0 ]]; then
  tail -80 "$OUT/run/alice.log" || true
  tail -80 "$OUT/run/bob.log" || true
  exit 1
fi

python3 scripts/compare_secure_step_trace.py \
  --secure_dir "$OUT/secure_dump" \
  --plain_dir "$PLAIN_DIR" \
  --run_dir "$OUT/run" \
  --out_dir "$BASE_ROOT/compare" \
  > "$BASE_ROOT/compare.log" 2>&1

cat "$BASE_ROOT/compare/summary.json"
echo
head -80 "$BASE_ROOT/compare/report.md"
