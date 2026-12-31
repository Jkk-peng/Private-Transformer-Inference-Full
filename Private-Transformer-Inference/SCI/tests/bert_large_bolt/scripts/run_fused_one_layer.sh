#!/usr/bin/env bash
set -euo pipefail

id="${1:-100}"
tag="${2:-fused_one_layer}"
old_root="${OLD_ROOT:-/tmp/pti_fused_v4_debug_l1_dumps64c_id100_20260625_183343}"
root="${ROOT:-/tmp/pti_${tag}_id${id}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$root"
for d in plain_real plain_secure_poly plain_layerwise plain_fixed_deg4 plain_fixed_layerwise; do
  ln -sfn "$old_root/$d" "$root/$d"
done
mkdir -p "$root/heopt_deg4_fused/secure_dump"

safe_tag="${tag//[^A-Za-z0-9_]/_}"
echo "$root" >"/tmp/pti_${safe_tag}_latest.root"

: "${BASE_PORT:=22000}"
: "${CPU_THREADS:=64}"
: "${THREADS_PER_PARTY:=64}"
: "${HE_THREADS:=64}"
: "${MPC_THREADS:=64}"

env \
  RUN_PLAIN=0 \
  RUN_VARIANTS=heopt_deg4_fused \
  RUN_COMPARE="${RUN_COMPARE:-0}" \
  BLB_CKKS_DEBUG_DUMP="${BLB_CKKS_DEBUG_DUMP:-0}" \
  BLB_CKKS_DEBUG_DUMP_DIR="${BLB_CKKS_DEBUG_DUMP_DIR:-$root/heopt_deg4_fused/secure_dump}" \
  BLB_ENCODER_FINAL_REVEAL="${BLB_ENCODER_FINAL_REVEAL:-1}" \
  LAYERS=1 \
  CPU_THREADS="$CPU_THREADS" \
  THREADS_PER_PARTY="$THREADS_PER_PARTY" \
  HE_THREADS="$HE_THREADS" \
  MPC_THREADS="$MPC_THREADS" \
  BASE_PORT="$BASE_PORT" \
  bash scripts/run_e2e_three_variants_full.sh "$id" "$root"

echo "$root"
