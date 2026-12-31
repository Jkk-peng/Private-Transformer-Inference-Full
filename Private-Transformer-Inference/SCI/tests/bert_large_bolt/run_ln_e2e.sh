#!/bin/bash
# End-to-end LN_part2 round-trip validation.  Goes through:
#   shares -> mpc_to_ckks -> [CKKS chain] -> decrypt -> ckks_to_mpc -> shares
#
# Reports RMSE / abs-max / percentile errors across all slots.  A
# successful conversion run shows RMSE that grows GRACEFULLY with the
# CKKS chain depth (encrypt-only ~ pure-protocol RMSE; full mp+ctct
# chain dominated by CKKS scale-budget noise) and never explodes.
set -e
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt
pkill -f test_ln_e2e 2>/dev/null || true; sleep 1

run() {
  local LBL=$1; shift
  rm -f e2e_${LBL}_alice.log e2e_${LBL}_bob.log
  echo "=== ${LBL}  args: $@ ==="; date
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_ln_e2e r=1 p=8940 "$@" >e2e_${LBL}_alice.log 2>&1 &
  local A=$!; sleep 1
  /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_ln_e2e r=2 p=8940 ip=127.0.0.1 "$@" >e2e_${LBL}_bob.log 2>&1 &
  local B=$!
  wait $A $B || true
  date
  grep -E "LN_E2E\] (DONE|post-chain|Q|Q_back|pts_back\[0\])" e2e_${LBL}_alice.log | head -8
  grep -E "LN_E2E\] DONE" e2e_${LBL}_bob.log | head -2
}

# BMM2_LN production scales (matches Plan E ckks_to_mpc call site).
# Scale config: poly_mod=32768, fft=25, MPC=20, HE plaintext=44, ell=40.
# Chain modes:
#   0  encrypt + decrypt only      (parms_lvl=L, scale=2^44)
#   1  + rescale_to_next + lvl1    (parms_lvl=1, scale=2^(44-60))
#   2  + ct*pt(1.0) + rescale + lvl1 (gamma=1)
#   3  + ct*pt(1.0) + ct*ct(1.0) + 2x rescale + lvl1 (full identity LN)
run BMM2_chain0_encdec   chain=0 s_mpc=20 s_he=44 fft_scale=25 ell=40 npoly=1
run BMM2_chain1_rescale  chain=1 s_mpc=20 s_he=44 fft_scale=25 ell=40 npoly=1
run BMM2_chain2_mp1      chain=2 s_mpc=20 s_he=44 fft_scale=25 ell=40 npoly=1
run BMM2_chain3_mp_ctct  chain=3 s_mpc=20 s_he=44 fft_scale=25 ell=40 npoly=1

# Extra: verify chain modes at LIN2_LN (HE=43) and LIN_GELU (HE=46)
# block scales (chain 2 = ct*pt only, the dominant production pattern).
run LIN2_chain2_mp1     chain=2 s_mpc=20 s_he=43 fft_scale=25 ell=40 npoly=1
run LINGELU_chain2_mp1  chain=2 s_mpc=20 s_he=46 fft_scale=25 ell=40 npoly=1
