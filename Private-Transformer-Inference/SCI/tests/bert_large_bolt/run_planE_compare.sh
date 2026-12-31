#!/bin/bash
# Compare: int FFT with l_FFT=bit_out (delta=0) vs l_FFT=bit_out+40 (delta=40)
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f ckks_bert_large_main 2>/dev/null || true
sleep 1

run_one() {
  local DELTA=$1
  local SUFFIX=$2
  rm -f planE_${SUFFIX}_*.log
  echo "=== Run delta=${DELTA} suffix=${SUFFIX} ==="
  date
  BLB_USE_INT_FFT=1 BLB_LFFT_DELTA=${DELTA} BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
    /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=1 p=8912 N=128 ip=127.0.0.1 path=./dataset/quantize/mrpc_uniform id=0 >planE_${SUFFIX}_alice.log 2>&1 &
  local A=$!
  sleep 3
  BLB_USE_INT_FFT=1 BLB_LFFT_DELTA=${DELTA} BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 BLB_VERIFY_LN_PART2=1 BLB_VERIFY_LN_PART2_SHARES=1 BLB_DISABLE_HALF_PACK=1 \
    /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/ckks_bert_large_main r=2 p=8912 N=128 ip=127.0.0.1 path=./dataset/quantize/mrpc_uniform id=0 >planE_${SUFFIX}_bob.log 2>&1 &
  local B=$!
  while ps -p $A -p $B >/dev/null 2>&1; do sleep 5; done
  date
}

run_one 0 intfft_d0
run_one 40 intfft_d40
