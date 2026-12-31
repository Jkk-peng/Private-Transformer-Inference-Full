#!/bin/bash
# Block-2 verification: dump per-ct decoded slot values from
# layer_norm_part2_attention so we can compare to scripts/dump_block2_ref.py
# ground truth (block2_L0_S0.summary.txt). Single layer, sample 0.
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
killall -9 ckks_bert_large_main 2>/dev/null || true
sleep 1
rm -f block2_alice.log block2_bob.log
date
# Default weights_dir in ckks_bert_basic.cpp now points to mrpc_uniform/
# (scale 2^12), matching our inputs and the dump_block2_ref.py reference. No
# BLB_WEIGHTS_DIR override needed; keep an explicit absolute path here only
# if you want a cwd-independent run.
# Optional: BLB_DELTA_WEIGHT=1 replaces layer 0 Q/K/V with a delta
# (W[h=0][i=0][k=0]=1, rest=0; bias=0) so the output cts encode known
# functions of H1[:,0]. Combined with BLB_DUMP_FULL_SLOTS=path it dumps
# every ct's 16384 slots to a text file, fed into scripts/analyze_delta.py
# to reverse-engineer the cross-packing slot layout. Both default off so a
# plain ``bash run_block2_verify.sh`` still does the normal real-weight run.
DELTA="${BLB_DELTA_WEIGHT:-0}"
DUMP_PATH="${BLB_DUMP_FULL_SLOTS:-}"
# Default ON: column-block repack at MPC layer (see ckks_bert.cpp comment).
# Set BLB_REPACK_BSGS=0 to fall back to the legacy row-major slice for A/B.
REPACK="${BLB_REPACK_BSGS:-1}"
echo "launching alice..."
BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_BLOCK2=1 BLB_DISABLE_HALF_PACK=1 \
BLB_DELTA_WEIGHT="$DELTA" \
BLB_REPACK_BSGS="$REPACK" \
  stdbuf -oL -eL /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=1 p=8912 N=128 ip=127.0.0.1 \
  path=./dataset/quantize/mrpc_uniform id=0 >block2_alice.log 2>&1 &
ALICE_PID=$!
echo "alice pid=$ALICE_PID"
sleep 3
echo "launching bob..."
BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_BLOCK2=1 BLB_DISABLE_HALF_PACK=1 \
BLB_DELTA_WEIGHT="$DELTA" \
BLB_DUMP_FULL_SLOTS="$DUMP_PATH" \
BLB_REPACK_BSGS="$REPACK" \
  stdbuf -oL -eL /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=2 p=8912 N=128 ip=127.0.0.1 \
  path=./dataset/quantize/mrpc_uniform id=0 >block2_bob.log 2>&1 &
BOB_PID=$!
echo "bob pid=$BOB_PID"
echo "started; waiting for completion..."
wait $ALICE_PID $BOB_PID || true
echo "done"
