#!/bin/bash
# Plan E: end-to-end LN_part2 share verification with the NEW
# Pi_Ext-based ring_to_field implementation (XTProtocol::s_extend).
# Unlike Plan D, the offset is ENABLED here -- with the new protocol,
# the offset is REQUIRED for correctness (the previous Plan D had to
# disable it because the local left-shift path produced shares that
# were not uniform in Z_2^bit_ext, so the offset failed to cancel and
# poisoned ct*ct slot values).
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f ckks_bert_large_main 2>/dev/null || true
sleep 1
rm -f planE_*.log
date
echo "launching alice... (Plan E: Pi_Ext path, offset ENABLED)"
BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=1 p=8912 N=128 ip=127.0.0.1 \
  path=./dataset/quantize/mrpc_uniform id=0 >planE_alice.log 2>&1 &
ALICE_PID=$!
echo "alice pid=$ALICE_PID"
sleep 3
echo "launching bob... (Plan E: Pi_Ext path, offset ENABLED)"
BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=2 p=8912 N=128 ip=127.0.0.1 \
  path=./dataset/quantize/mrpc_uniform id=0 >planE_bob.log 2>&1 &
BOB_PID=$!
echo "bob pid=$BOB_PID"
echo "started; waiting for completion..."
wait $ALICE_PID $BOB_PID || true
echo "done"
