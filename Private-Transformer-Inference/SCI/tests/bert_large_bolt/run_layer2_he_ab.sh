#!/usr/bin/env bash
set -u

VARIANT="$1"
SID="${2:-407}"
PORT="${3:-21020}"

BASE=/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI
TEST=$BASE/tests/bert_large_bolt
BIN=$BASE/build/bin/ckks_bert_large_main
DATA=/var/tmp/root-home/model_weights/bolt/quantize/mrpc
INPUT_DIR=$DATA/weights_txt
OUTROOT=$TEST/perf_reports/layer2_he_legacy_opt_20260522_2130
RUN=$OUTROOT/${VARIANT}_id${SID}_p${PORT}

mkdir -p "$RUN/secure_dump"
cd "$TEST" || exit 2

if [ "$VARIANT" = "legacy" ]; then
  OPT_FLAGS=(
    BLB_OPT_HE12=0
    BLB_OPT_HE_BLOCK12=0
    BLB_BLOCK2_STRICT_GRAPH=0
    BLB_SOFTMAX_OPT_SCALE_PLAN=0
    BLB_BLOCK4_STRICT_GRAPH=0
    BLB_OPT_HE_BLOCK5=0
    BLB_BLOCK5_STRICT_GRAPH=0
  )
elif [ "$VARIANT" = "optimized" ]; then
  OPT_FLAGS=(
    BLB_OPT_HE12=1
    BLB_OPT_HE_BLOCK12=1
    BLB_BLOCK2_STRICT_GRAPH=1
    BLB_SOFTMAX_OPT_SCALE_PLAN=1
    BLB_BLOCK4_STRICT_GRAPH=1
    BLB_OPT_HE_BLOCK5=1
    BLB_BLOCK5_STRICT_GRAPH=1
  )
else
  echo "unknown variant: $VARIANT" >&2
  exit 2
fi

COMMON_ENV=(
  BLB_CKKS_RUN_INFERENCE=1
  BLB_CKKS_NUM_LAYERS=3
  BLB_CKKS_INPUT_DIR=$INPUT_DIR
  BLB_WEIGHTS_DIR=$INPUT_DIR
  BLB_CKKS_DEBUG_DUMP=0
  "BLB_CKKS_REVEAL_ONLY_TAG=L2 step8 OUT"
  "BLB_CKKS_DEBUG_DUMP_TAG=L2 step8 OUT"
  BLB_CKKS_DEBUG_DUMP_DIR=$RUN/secure_dump
  BLB_DISABLE_HALF_PACK=1
  BLB_BLOCK4_RESIDUAL_MPC=0
  BLB_LOCAL_THREADS=20
  BLB_MPC_THREADS=8
  BLB_CONVERSION_THREADS=8
  BLB_HE_CORE_THREADS=32
  BLB_HE_CORE_MAX_THREADS=64
  OMP_NUM_THREADS=32
  OMP_DYNAMIC=FALSE
  BLB_BLOCK2_QK_PRODUCT_THREADS=8
  BLB_BLOCK2_CKKS2MPC_MERGE_OUTPUTS=0
  BLB_BLOCK5_CKKS2MPC_MERGE_GELU_BRANCHES=0
  BLB_BLOCK4_PREP_THREADS=32
  BLB_BLOCK4_PRODUCT_THREADS=32
  BLB_BLOCK4_PARALLEL_T=1
  BLB_BLOCK4_DIAG_TO_COL_THREADS=32
  BLB_BLOCK4_DIAG_TO_COL_PARALLEL=1
  BLB_BLOCK4_WO_BABY_THREADS=32
  BLB_BLOCK4_WO_PRODUCT_THREADS=32
  BLB_BLOCK4_WO_FINAL_THREADS=32
  BLB_BLOCK5_GELU_HE_THREADS=32
  BLB_BLOCK5_FFN1_BABY_THREADS=32
  BLB_BLOCK5_FFN1_PRODUCT_THREADS=32
  BLB_BLOCK5_FFN1_FINAL_THREADS=32
  BLB_BLOCK1_FFN2_BABY_THREADS=32
  BLB_BLOCK1_FFN2_PRODUCT_THREADS=32
  BLB_BLOCK1_FFN2_FINAL_THREADS=32
  BLB_CKKS2MPC_STAGE_TIMING=1
)

{
  printf 'variant=%s\n' "$VARIANT"
  printf 'sample_id=%s\n' "$SID"
  printf 'port=%s\n' "$PORT"
  printf 'run_dir=%s\n' "$RUN"
  printf 'input_dir=%s\n' "$INPUT_DIR"
  printf '%s\n' "${COMMON_ENV[@]}"
  printf '%s\n' "${OPT_FLAGS[@]}"
} > "$RUN/env.txt"

(
  env "${COMMON_ENV[@]}" "${OPT_FLAGS[@]}" /usr/bin/time -v "$BIN" \
  r=1 p="$PORT" ip=127.0.0.1 nt=8 path="$DATA" id="$SID" \
  > "$RUN/alice.log" 2> "$RUN/alice.err"
  echo $? > "$RUN/alice.status"
) &
ALICE_PID=$!

sleep 3

env "${COMMON_ENV[@]}" "${OPT_FLAGS[@]}" /usr/bin/time -v "$BIN" \
  r=2 p="$PORT" ip=127.0.0.1 nt=8 path="$DATA" id="$SID" \
  > "$RUN/bob.log" 2> "$RUN/bob.err"
echo $? > "$RUN/bob.status"

wait "$ALICE_PID"
ALICE_WAIT=$?
if [ ! -f "$RUN/alice.status" ]; then
  echo "$ALICE_WAIT" > "$RUN/alice.status"
fi

echo "DONE variant=$VARIANT alice=$(cat "$RUN/alice.status") bob=$(cat "$RUN/bob.status") run=$RUN"
