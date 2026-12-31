#!/bin/bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f test_conv_roundtrip 2>/dev/null || true
sleep 1
rm -f rt_h20_diag_alice.log rt_h20_diag_bob.log
date
/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip \
  r=1 p=8938 N=16384 s_mpc=13 s_he=20 fft_scale=20 ell=37 npoly=1 \
  >rt_h20_diag_alice.log 2>&1 &
A=$!
sleep 1
/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip \
  r=2 p=8938 ip=127.0.0.1 N=16384 s_mpc=13 s_he=20 fft_scale=20 ell=37 npoly=1 \
  >rt_h20_diag_bob.log 2>&1 &
B=$!
wait $A $B
date
