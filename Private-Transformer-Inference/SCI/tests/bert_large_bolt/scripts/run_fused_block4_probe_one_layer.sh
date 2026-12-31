#!/usr/bin/env bash
set -euo pipefail

id="${1:-100}"
tag="${2:-fused_block4_probe}"
old_root="${OLD_ROOT:-/tmp/pti_fused_v4_debug_l1_dumps64c_id100_20260625_183343}"
root="${ROOT:-/tmp/pti_${tag}_id${id}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$root" "$root/block4_result" "$root/block4_stage"
for d in plain_real plain_secure_poly plain_layerwise plain_fixed_deg4 plain_fixed_layerwise; do
  ln -sfn "$old_root/$d" "$root/$d"
done

safe_tag="${tag//[^A-Za-z0-9_]/_}"
echo "$root" >"/tmp/pti_${safe_tag}_latest.root"

: "${BASE_PORT:=19600}"
: "${CPU_THREADS:=64}"
: "${THREADS_PER_PARTY:=64}"
: "${HE_THREADS:=64}"
: "${MPC_THREADS:=64}"

env \
  RUN_PLAIN=0 \
  RUN_VARIANTS=heopt_deg4_fused \
  RUN_COMPARE=0 \
  LAYERS=1 \
  CPU_THREADS="$CPU_THREADS" \
  THREADS_PER_PARTY="$THREADS_PER_PARTY" \
  HE_THREADS="$HE_THREADS" \
  MPC_THREADS="$MPC_THREADS" \
  BLB_STOP_AFTER_SOFTMAX_V=1 \
  BLB_BLOCK4_RESULT_DUMP_DIR="$root/block4_result" \
  BLB_BLOCK4_STAGE_DUMP_DIR="$root/block4_stage" \
  BLB_BLOCK4_DUMP_T_LIST="${BLB_BLOCK4_DUMP_T_LIST:-1,2,5}" \
  BASE_PORT="$BASE_PORT" \
  bash scripts/run_e2e_three_variants_full.sh "$id" "$root"

echo "$root"
