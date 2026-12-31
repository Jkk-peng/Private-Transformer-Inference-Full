#!/bin/bash
# Verify transformer_block_one step3 (softmax) only. The program exits right
# after revealing/dumping softmax(qk), so this is faster than a full layer run.
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
killall -9 ckks_bert_large_main 2>/dev/null || true
sleep 1
rm -rf debug_softmax
mkdir -p debug_softmax
rm -f softmax_alice.log softmax_bob.log

PORT="${BLB_PORT:-8913}"
DATASET="${BLB_DATASET:-./dataset/quantize/mrpc_uniform}"
SAMPLE="${BLB_SAMPLE_ID:-0}"

COMMON_ENV=(
  BLB_CKKS_RUN_INFERENCE=1
  BLB_CKKS_NUM_LAYERS=1
  BLB_CKKS_DEBUG_DUMP=1
  BLB_CKKS_DEBUG_DUMP_DIR=debug_softmax
  "BLB_CKKS_DEBUG_DUMP_TAG=step3 OUT softmax"
  BLB_STOP_AFTER_SOFTMAX=1
  BLB_DISABLE_HALF_PACK=1
)

echo "launching alice on port ${PORT}..."
env "${COMMON_ENV[@]}" \
  stdbuf -oL -eL /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main \
  r=1 p="${PORT}" N=128 ip=127.0.0.1 path="${DATASET}" id="${SAMPLE}" \
  >softmax_alice.log 2>&1 &
ALICE_PID=$!

sleep 3
echo "launching bob on port ${PORT}..."
env "${COMMON_ENV[@]}" \
  stdbuf -oL -eL /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main \
  r=2 p="${PORT}" N=128 ip=127.0.0.1 path="${DATASET}" id="${SAMPLE}" \
  >softmax_bob.log 2>&1 &
BOB_PID=$!

echo "started; waiting for completion..."
wait "$ALICE_PID" "$BOB_PID"
echo "done"
