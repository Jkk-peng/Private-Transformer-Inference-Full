#!/usr/bin/env bash
set -euo pipefail

ID="${1:-392}"
ELL="${2:-40}"
THREADS="${THREADS:-20}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCI_DIR="$(cd "${ROOT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${SCI_DIR}/.." && pwd)"
BIN="${SCI_DIR}/build/bin/ckks_bert_large_main"
WEIGHTS_DIR="${WEIGHTS_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt}"
DATASET_DIR="${DATASET_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/perf_reports/block4_vscale_probe_id${ID}_ell${ELL}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${RUN_ROOT}"
echo "run_root=${RUN_ROOT}" | tee "${RUN_ROOT}/status.log"
echo "sample_id=${ID} ell=${ELL} threads=${THREADS}" | tee -a "${RUN_ROOT}/status.log"

python3 "${ROOT_DIR}/scripts/dump_plain_step_trace.py" \
  --repo_root "${REPO_ROOT}" \
  --weights_dir "${WEIGHTS_DIR}" \
  --sample_id "${ID}" \
  --out_dir "${RUN_ROOT}/plain_deg4" \
  > "${RUN_ROOT}/plain_deg4.log" 2>&1

pick_free_port() {
  python3 - "${THREADS}" <<'PY'
import random, socket, sys
threads = int(sys.argv[1])
window = max(threads + 128, 192)
lo, hi = 22000, 56000 - window
for _ in range(2000):
    base = random.randint(lo, hi)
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
  shift
  local out="${RUN_ROOT}/${variant}"
  local port
  port="$(pick_free_port)"
  mkdir -p "${out}/run" "${out}/secure_dump" "${out}/compare"
  echo "[run] ${variant} port=${port}" | tee -a "${RUN_ROOT}/status.log"

  local common_env=(
    OMP_NUM_THREADS="${THREADS}"
    BLB_MPC_THREADS="${THREADS}"
    BLB_CKKS_RUN_INFERENCE=1
    BLB_CKKS_NUM_LAYERS=1
    BLB_SKIP_HEAD=1
    BLB_CKKS_REAL_WEIGHTS=1
    BLB_WEIGHTS_DIR="${WEIGHTS_DIR}"
    BLB_CKKS_WEIGHTS_DIR="${WEIGHTS_DIR}"
    BLB_CKKS_INPUT_DIR="${WEIGHTS_DIR}"
    BLB_CKKS_LABELS="${WEIGHTS_DIR}/labels.txt"
    BLB_CKKS_PREDS="${WEIGHTS_DIR}/preds.txt"
    BLB_DISABLE_HALF_PACK=1
    BLB_BLOCK4_RESIDUAL_MPC=0
    BLB_CKKS_DEBUG_DUMP=1
    BLB_CKKS_DEBUG_DUMP_LAYERS=0
    BLB_CKKS_REVEAL_ONLY_TAG=OUT
    BLB_CKKS_DEBUG_DUMP_TAG=OUT
    BLB_CKKS_DEBUG_DUMP_DIR="${out}/secure_dump"
    BLB_REVEAL_FFN2=1
    BLB_REVEAL_FFN2_LAYERS=0
    BLB_ENCODER_FINAL_REVEAL=1
    BLB_USE_INT_FFT=1
    BLB_BLOCK12_ELL="${ELL}"
    BLB_BLOCK23_ELL="${ELL}"
    BLB_BLOCK34_ELL="${ELL}"
    BLB_MPC_EXT_ELL="${BLB_MPC_EXT_ELL:-64}"
    BLB_RESIDUAL_MIN_DIRECT_LIFT=15
    BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE:-32}"
    BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE="${BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE:-25}"
    BLB_BLOCK5_FFN_RESIDUAL_SAFE_CKKS2MPC=1
    BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE="${BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE:-32}"
    BLB_GELU_DEGREE=4
    BLB_OPT_HE12=1
    BLB_OPT_HE_BLOCK12=1
    BLB_BLOCK2_STRICT_GRAPH=1
    BLB_SOFTMAX_OPT_SCALE_PLAN=1
    BLB_BLOCK4_STRICT_GRAPH=1
    BLB_OPT_HE_BLOCK5=1
    BLB_BLOCK5_STRICT_GRAPH=1
  )

  (
    cd "${ROOT_DIR}"
    env "${common_env[@]}" "$@" \
      "${BIN}" r=1 p="${port}" nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
      > "${out}/run/alice.log" 2>&1
  ) &
  local alice_pid=$!

  sleep "${BOB_START_DELAY:-2}"
  (
    cd "${ROOT_DIR}"
    env "${common_env[@]}" "$@" \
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
    --plain_dir "${RUN_ROOT}/plain_deg4" \
    --run_dir "${out}/run" \
    --out_dir "${out}/compare" \
    > "${out}/compare/compare.stdout.log" 2> "${out}/compare/compare.stderr.log"
}

run_variant current_v24_user_graph

run_variant v35_fig2_attn77 \
  BLB_BLOCK4_HIGH_V_GRAPH=1 \
  BLB_BLOCK4_V_DIRECT_SCALE=35 \
  BLB_BLOCK4_V_SOURCE_MASK_SCALE=15 \
  BLB_BLOCK4_FINAL_OUT_SCALE=39 \
  BLB_BLOCK4_PRODUCT_RESCALE_DROP=60 \
  BLB_BLOCK4_PLACEMENT_MASK_SCALE=14 \
  BLB_BLOCK4_WO_WEIGHT_SCALE=24 \
  BLB_BLOCK4_RESIDUAL_SCALE=77 \
  BLB_BLOCK4_LN_MEAN_PT_SCALE=20 \
  BLB_BLOCK4_LN_MEAN_OUT_SCALE=37 \
  BLB_BLOCK4_LN_SQUARE_RESCALE=0 \
  BLB_BLOCK4_LN_SQUARE_OUT_SCALE=74 \
  BLB_BLOCK4_LN_VAR_PT_SCALE=20 \
  BLB_BLOCK4_LN_VAR_RESCALE=1 \
  BLB_BLOCK4_LN_VAR_OUT_SCALE=34

python3 - "${RUN_ROOT}" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
variants = ["current_v24_user_graph", "v35_fig2_attn77"]
signals = [
    "L0_step2_OUT_packed_V.txt",
    "L0_step3_OUT_softmax_qk_.txt",
    "L0_step4_OUT_x_flat_avg.txt",
    "L0_step4_OUT_sigma_flat.txt",
    "L0_step5_OUT_x_flat_avg.txt",
    "L0_step5_OUT_sigma_flat.txt",
    "L0_step7_OUT_post_gelu.txt",
    "L0_step8_OUT_x_flat_avg.txt",
    "L0_step8_OUT_sigma_flat.txt",
]
with (root / "block4_vscale_probe_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "signal", "corr", "rmse", "max_abs",
                "secure_abs_max", "plain_abs_max"])
    for variant in variants:
        stats = root / variant / "compare" / "step_error_stats.csv"
        rows = {r.get("name") or r.get("file"): r
                for r in csv.DictReader(stats.open())}
        for signal in signals:
            r = rows.get(signal)
            if r:
                w.writerow([variant, signal, r.get("corr"), r.get("rmse"),
                            r.get("max_abs"), r.get("secure_abs_max"),
                            r.get("plain_abs_max")])

with (root / "block4_vscale_probe_scale_lines.txt").open("w") as f:
    for variant in variants:
        f.write(f"===== {variant} =====\n")
        log = root / variant / "run" / "alice.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        for line in text.splitlines():
            if ("BLOCK_4_LINEAR2_LN" in line or
                "Coeffs:" in line or
                "[BLB block4 scale sync]" in line or
                "[BLB residual]" in line or
                "[BLB block4 softmax_v_mhp_all] scale chain" in line or
                "[BLB block4 diag->col]" in line or
                "[BLB block4 sv->Wo]" in line or
                "[BLB block4 Wo" in line or
                "[BLB block4 LN] scale plan" in line or
                "[DBG-HE step4] after linear_2" in line or
                "[DBG-HE step4] after residual" in line):
                f.write(line + "\n")
        f.write("\n")
print(root / "block4_vscale_probe_summary.csv")
print(root / "block4_vscale_probe_scale_lines.txt")
PY

echo "[ok] report root: ${RUN_ROOT}" | tee -a "${RUN_ROOT}/status.log"
