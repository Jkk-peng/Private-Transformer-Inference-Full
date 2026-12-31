#!/usr/bin/env bash
set -euo pipefail

cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

ID="${1:-408}"
VARIANT="${2:-optimized}"
RUN_ROOT="${3:-perf_reports/one_variant_l0_${VARIANT}_id${ID}_$(date +%Y%m%d_%H%M%S)}"
BASE_PORT="${BASE_PORT:-15220}"
BIN="../../build/bin/ckks_bert_large_main"
WEIGHTS="/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt"
DATASET="/var/tmp/root-home/model_weights/bolt/quantize/mrpc"

mkdir -p "$RUN_ROOT/$VARIANT/run" "$RUN_ROOT/$VARIANT/secure_dump"
out="$RUN_ROOT/$VARIANT"

case "$VARIANT" in
  optimized)
    extra_env=(
      BLB_OPT_HE12=1
      BLB_OPT_HE_BLOCK12=1
      BLB_BLOCK2_STRICT_GRAPH=1
      BLB_SOFTMAX_OPT_SCALE_PLAN=1
      BLB_BLOCK4_STRICT_GRAPH=1
      BLB_OPT_HE_BLOCK5=1
      BLB_BLOCK5_STRICT_GRAPH=1
    )
    ;;
  heopt_deg4)
    extra_env=(
      BLB_OPT_HE12=1
      BLB_OPT_HE_BLOCK12=1
      BLB_BLOCK2_STRICT_GRAPH=1
      BLB_SOFTMAX_OPT_SCALE_PLAN=1
      BLB_BLOCK4_STRICT_GRAPH=1
      BLB_OPT_HE_BLOCK5=1
      BLB_BLOCK5_STRICT_GRAPH=1
      BLB_GELU_DEGREE=4
    )
    ;;
  legacy)
    extra_env=(
      BLB_OPT_HE12=0
      BLB_OPT_HE_BLOCK12=0
      BLB_BLOCK2_STRICT_GRAPH=0
      BLB_SOFTMAX_OPT_SCALE_PLAN=0
      BLB_BLOCK4_STRICT_GRAPH=0
      BLB_OPT_HE_BLOCK5=0
      BLB_BLOCK5_STRICT_GRAPH=0
      BLB_GELU_DEGREE=4
    )
    ;;
  *)
    echo "unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

run_party() {
  local role="$1"
  local log_name="$2"
  env \
    BLB_CKKS_RUN_INFERENCE=1 \
    BLB_CKKS_NUM_LAYERS=1 \
    BLB_SKIP_HEAD=1 \
    BLB_BLOCK4_RESIDUAL_MPC=0 \
    BLB_REVEAL_FFN2=1 \
    BLB_REVEAL_FFN2_LAYERS=0 \
    BLB_CKKS_REVEAL_ONLY_TAG=OUT \
    BLB_CKKS_DEBUG_DUMP_TAG=OUT \
    BLB_CKKS_DEBUG_DUMP_DIR="$out/secure_dump" \
    BLB_CKKS_REAL_WEIGHTS=1 \
    BLB_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_WEIGHTS_DIR="$WEIGHTS" \
    BLB_CKKS_INPUT_DIR="$WEIGHTS" \
    BLB_CKKS_LABELS="$DATASET/labels.txt" \
    BLB_CKKS_PREDS="$DATASET/preds.txt" \
    "${extra_env[@]}" \
    "$BIN" r="$role" p="$BASE_PORT" ip=127.0.0.1 path="$DATASET" id="$ID" \
    > "$out/run/$log_name" 2>&1
}

echo "run_root=$(pwd)/$RUN_ROOT"
echo "variant=$VARIANT id=$ID port=$BASE_PORT"
run_party 1 alice.log &
apid=$!
sleep 3
run_party 2 bob.log &
bpid=$!
wait "$apid"
echo $? > "$out/run/alice.exit"
wait "$bpid"
echo $? > "$out/run/bob.exit"
echo "DONE $(date)"
