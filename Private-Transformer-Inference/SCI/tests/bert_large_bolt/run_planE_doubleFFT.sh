#!/bin/bash
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f ckks_bert_large_main 2>/dev/null || true
sleep 1
rm -f planE_doublefft_*.log
date
BLB_USE_INT_FFT=0 BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=1 p=8912 N=128 ip=127.0.0.1 path=./dataset/quantize/mrpc_uniform id=0 >planE_doublefft_alice.log 2>&1 &
A=$!
sleep 3
BLB_USE_INT_FFT=0 BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=2 p=8912 N=128 ip=127.0.0.1 path=./dataset/quantize/mrpc_uniform id=0 >planE_doublefft_bob.log 2>&1 &
B=$!
wait $A $B || true
date
