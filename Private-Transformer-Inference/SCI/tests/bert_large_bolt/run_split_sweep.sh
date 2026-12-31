#!/bin/bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f test_conv_roundtrip 2>/dev/null || true; sleep 1

run() {
  local LBL=$1; shift
  rm -f rt_${LBL}_alice.log rt_${LBL}_bob.log
  echo "=== ${LBL}  args: $@ ==="; date
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip r=1 p=8924 N=16384 "$@" >rt_${LBL}_alice.log 2>&1 &
  local A=$!; sleep 1
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip r=2 p=8924 ip=127.0.0.1 N=16384 "$@" >rt_${LBL}_bob.log 2>&1 &
  local B=$!
  wait $A $B || true
  date
  grep -E "DONE|STAGE5 post-FFT slots" rt_${LBL}_alice.log | head -10
}

run hb25_f20_m13 s_mpc=13 s_he=25 fft_scale=20 ell=37 npoly=2
run all20        s_mpc=20 s_he=20 fft_scale=20 ell=40 npoly=2
run h25_f20_m20  s_mpc=20 s_he=25 fft_scale=20 ell=40 npoly=2
run h30_f20_m13  s_mpc=13 s_he=30 fft_scale=20 ell=37 npoly=2
# Isolate post-FFT shift only: HE=FFT (no pre-FFT scale shift), MPC<FFT
run h20_f20_m13  s_mpc=13 s_he=20 fft_scale=20 ell=37 npoly=2
# Isolate pre-FFT shift only: FFT=MPC (no post-FFT scale shift), HE>FFT
run h25_f13_m13  s_mpc=13 s_he=25 fft_scale=13 ell=37 npoly=2
