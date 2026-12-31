#!/usr/bin/env bash
set -euo pipefail

ID="${1:-401}"
ELL="${2:-40}"
THREADS="${THREADS:-20}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCI_DIR="$(cd "${ROOT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${SCI_DIR}/.." && pwd)"
BIN="${SCI_DIR}/build/bin/ckks_bert_large_main"
WEIGHTS_DIR="${WEIGHTS_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt}"
DATASET_DIR="${DATASET_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc}"
APPROX_CFG="${ROOT_DIR}/configs/approx_per_dataset.json"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/perf_reports/residual_scale_three_variants_id${ID}_ell${ELL}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${RUN_ROOT}"
echo "run_root=${RUN_ROOT}" | tee "${RUN_ROOT}/status.log"
echo "sample_id=${ID} ell=${ELL} threads=${THREADS}" | tee -a "${RUN_ROOT}/status.log"

echo "[plain] dumping degree-4 plaintext trace" | tee -a "${RUN_ROOT}/status.log"
python3 "${ROOT_DIR}/scripts/dump_plain_step_trace.py" \
  --repo_root "${REPO_ROOT}" \
  --weights_dir "${WEIGHTS_DIR}" \
  --sample_id "${ID}" \
  --out_dir "${RUN_ROOT}/plain_deg4" \
  > "${RUN_ROOT}/plain_deg4.log" 2>&1

echo "[plain] dumping layerwise-degree plaintext trace" | tee -a "${RUN_ROOT}/status.log"
python3 "${ROOT_DIR}/scripts/dump_plain_step_trace.py" \
  --repo_root "${REPO_ROOT}" \
  --weights_dir "${WEIGHTS_DIR}" \
  --sample_id "${ID}" \
  --approx_config "${APPROX_CFG}" \
  --approx_dataset mrpc \
  --approx_stage stage1 \
  --out_dir "${RUN_ROOT}/plain_layerwise" \
  > "${RUN_ROOT}/plain_layerwise.log" 2>&1

pick_free_port() {
  python3 - "${THREADS}" <<'PY'
import random
import socket
import sys

threads = int(sys.argv[1])
# The SCI runtime opens per-thread IOPack channels at port+i, port+i+50,
# and port+i+100.  Probe a whole window instead of a single socket,
# otherwise the linear setup can succeed and the threaded OT/GC setup can
# still collide.
window = max(threads + 128, 192)
lo, hi = 20000, 56000 - window
rng = random.Random()
for _ in range(2000):
    base = rng.randint(lo, hi)
    sockets = []
    try:
        for port in range(base, base + window):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
            sockets.append(s)
        print(base)
        break
    except OSError:
        for s in sockets:
            s.close()
else:
    raise SystemExit("failed to find a free contiguous port window")
for s in sockets:
    s.close()
PY
}

run_variant() {
  local variant="$1"
  local plain_dir="$2"
  shift 2
  local out="${RUN_ROOT}/${variant}"
  local port
  port="$(pick_free_port)"
  mkdir -p "${out}/run" "${out}/secure_dump" "${out}/compare"
  echo "[run] ${variant} port=${port}" | tee -a "${RUN_ROOT}/status.log"

  (
    cd "${ROOT_DIR}"
    env \
      OMP_NUM_THREADS="${THREADS}" \
      BLB_MPC_THREADS="${THREADS}" \
      BLB_CKKS_RUN_INFERENCE=1 \
      BLB_CKKS_NUM_LAYERS=1 \
      BLB_SKIP_HEAD=1 \
      BLB_CKKS_DEBUG_DUMP=1 \
      BLB_CKKS_DEBUG_DUMP_LAYERS=0 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="${out}/secure_dump" \
      BLB_REVEAL_FFN2=1 \
      BLB_REVEAL_FFN2_LAYERS=0 \
      BLB_ENCODER_FINAL_REVEAL=1 \
      BLB_USE_INT_FFT=1 \
      BLB_BLOCK12_ELL="${ELL}" \
      BLB_BLOCK23_ELL="${ELL}" \
      BLB_BLOCK34_ELL="${ELL}" \
      BLB_MPC_EXT_ELL="${BLB_MPC_EXT_ELL:-64}" \
      BLB_RESIDUAL_MIN_DIRECT_LIFT=15 \
      BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE:-32}" \
      BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE:-25}" \
      BLB_BLOCK5_FFN_RESIDUAL_SAFE_CKKS2MPC=1 \
      BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE:-32}" \
      "$@" \
      "${BIN}" r=1 p="${port}" nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
      > "${out}/run/alice.log" 2>&1
  ) &
  local alice_pid=$!

  sleep 2
  (
    cd "${ROOT_DIR}"
    env \
      OMP_NUM_THREADS="${THREADS}" \
      BLB_MPC_THREADS="${THREADS}" \
      BLB_CKKS_RUN_INFERENCE=1 \
      BLB_CKKS_NUM_LAYERS=1 \
      BLB_SKIP_HEAD=1 \
      BLB_CKKS_DEBUG_DUMP=1 \
      BLB_CKKS_DEBUG_DUMP_LAYERS=0 \
      BLB_CKKS_REVEAL_ONLY_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_TAG=OUT \
      BLB_CKKS_DEBUG_DUMP_DIR="${out}/secure_dump" \
      BLB_REVEAL_FFN2=1 \
      BLB_REVEAL_FFN2_LAYERS=0 \
      BLB_ENCODER_FINAL_REVEAL=1 \
      BLB_USE_INT_FFT=1 \
      BLB_BLOCK12_ELL="${ELL}" \
      BLB_BLOCK23_ELL="${ELL}" \
      BLB_BLOCK34_ELL="${ELL}" \
      BLB_MPC_EXT_ELL="${BLB_MPC_EXT_ELL:-64}" \
      BLB_RESIDUAL_MIN_DIRECT_LIFT=15 \
      BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE:-32}" \
      BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE:-25}" \
      BLB_BLOCK5_FFN_RESIDUAL_SAFE_CKKS2MPC=1 \
      BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE:-32}" \
      "$@" \
      "${BIN}" r=2 p="${port}" ip=127.0.0.1 nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
      > "${out}/run/bob.log" 2>&1
  ) &
  local bob_pid=$!

  local alice_status=0
  local bob_status=0
  wait "${alice_pid}" || alice_status=$?
  wait "${bob_pid}" || bob_status=$?
  echo "${alice_status}" > "${out}/run/alice.exit"
  echo "${bob_status}" > "${out}/run/bob.exit"
  echo "[done] ${variant} alice=${alice_status} bob=${bob_status}" | tee -a "${RUN_ROOT}/status.log"
  if [[ "${alice_status}" != "0" || "${bob_status}" != "0" ]]; then
    return 1
  fi

  python3 "${ROOT_DIR}/scripts/compare_secure_step_trace.py" \
    --secure_dir "${out}/secure_dump" \
    --plain_dir "${plain_dir}" \
    --run_dir "${out}/run" \
    --out_dir "${out}/compare" \
    > "${out}/compare.log" 2>&1
}

run_variant legacy_deg4 "${RUN_ROOT}/plain_deg4" \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=0 \
  BLB_OPT_HE_BLOCK12=0 \
  BLB_BLOCK2_STRICT_GRAPH=0 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=0 \
  BLB_BLOCK4_STRICT_GRAPH=0 \
  BLB_OPT_HE_BLOCK5=0 \
  BLB_BLOCK5_STRICT_GRAPH=0

run_variant heopt_deg4 "${RUN_ROOT}/plain_deg4" \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1

run_variant heopt_layerwise "${RUN_ROOT}/plain_layerwise" \
  BLB_GELU_APPROX_CONFIG="${APPROX_CFG}" \
  BLB_APPROX_DATASET=mrpc \
  BLB_APPROX_STAGE=stage1 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1

echo "[summary] key residual/conversion lines" | tee -a "${RUN_ROOT}/status.log"
grep -hE "BLB residual align|block2_lnpart2_residual_ckks2mpc|LNpart2 residual mod-switched|BLB BLOCK5 CKKS2MPC.*ffn_residual|ffn_residual_ckks2mpc_safe_rescale" \
  "${RUN_ROOT}"/*/run/alice.log > "${RUN_ROOT}/residual_conversion_lines.txt" || true

python3 - "${RUN_ROOT}" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
targets = [
    "L0_step4_OUT_x_flat_avg.txt",
    "L0_step6_OUT_x_array.txt",
    "L0_step6_OUT_ffn_residual.txt",
    "L0_step6_OUT_gelu_poly_flat.txt",
    "L0_step7_OUT_post_gelu.txt",
    "L0_step8_OUT_x_flat_avg.txt",
    "L0_step8_OUT_sigma_flat.txt",
]
out = root / "one_layer_error_summary.csv"
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "signal", "count", "max_abs", "mean_abs", "rmse",
                "secure_abs_max", "plain_abs_max", "rel_rmse_to_plain_rms"])
    for variant in ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]:
        stats_path = root / variant / "compare" / "step_error_stats.csv"
        if not stats_path.exists():
            continue
        rows = list(csv.DictReader(stats_path.open()))
        for target in targets:
            for row in rows:
                if row.get("file") == target or row.get("name") == target:
                    w.writerow([variant, target, row.get("count"), row.get("max_abs"),
                                row.get("mean_abs"), row.get("rmse"),
                                row.get("secure_abs_max"), row.get("plain_abs_max"),
                                row.get("rel_rmse_to_plain_rms")])
                    break
print(f"wrote {out}")
PY

echo "[ok] report root: ${RUN_ROOT}" | tee -a "${RUN_ROOT}/status.log"
