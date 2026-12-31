#!/bin/bash
# Pure-protocol round-trip at the EXACT production scales used by
# the BMM2_LN block (BLOCK_2_BMM2_LN in ckks_scale_config.h).
# This test does NOT exercise any CKKS encrypt/decrypt -- it goes
# straight through ckks_ntt -> ckks_intt with the new "two-precision"
# field_to_ring -> integer FFT -> right_shift/reduce pipeline, and
# verifies that mpc_to_ckks composed with ckks_to_mpc is the identity
# (modulo the inherent integer-FFT truncation noise).
#
# If RMSE here is small (~10^-4 LSB-level at scale 2^s_mpc), the
# protocol implementation of mpc_to_ckks AND ckks_to_mpc is correct.
# Any residual noise observed in the ACTUAL Plan E LN_part2 chain
# must therefore come from the CKKS chain itself (rescale to scale
# 2^12, ct*ct mults, etc.), not from the conversion protocol.
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f test_conv_roundtrip 2>/dev/null || true; sleep 1
run() {
  local LBL=$1; shift
  rm -f ln_proto_${LBL}_alice.log ln_proto_${LBL}_bob.log
  echo "=== ${LBL}  args: $@ ==="; date
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip r=1 p=8930 N=32768 "$@" >ln_proto_${LBL}_alice.log 2>&1 &
  local A=$!; sleep 1
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_conv_roundtrip r=2 p=8930 ip=127.0.0.1 N=32768 "$@" >ln_proto_${LBL}_bob.log 2>&1 &
  local B=$!
  wait $A $B || true
  date
  grep -E "ROUNDTRIP] DONE|STAGE5 post-FFT" ln_proto_${LBL}_alice.log | head -12
}
# BMM2_LN production: input_scale=44, fft_scale=25, MPC scale s=20, ell=40.
run BMM2_LN s_mpc=20 s_he=44 fft_scale=25 ell=40 npoly=2
# Linear2_LN production: input_scale=43, fft_scale=25, MPC scale 20, ell=40.
run LIN2_LN s_mpc=20 s_he=43 fft_scale=25 ell=40 npoly=2
# Linear+GeLU production: input_scale=46, fft_scale=25, MPC 20, ell=40.
run LIN_GELU s_mpc=20 s_he=46 fft_scale=25 ell=40 npoly=2
