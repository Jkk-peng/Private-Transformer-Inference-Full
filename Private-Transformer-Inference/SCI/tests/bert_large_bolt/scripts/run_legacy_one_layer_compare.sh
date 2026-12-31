#!/usr/bin/env bash
set -euo pipefail

ID="${1:-407}"
ELL="${2:-40}"
THREADS="${THREADS:-20}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCI_DIR="$(cd "${ROOT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${SCI_DIR}/.." && pwd)"
BIN="${SCI_DIR}/build/bin/ckks_bert_large_main"
WEIGHTS_DIR="${WEIGHTS_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt}"
DATASET_DIR="${DATASET_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc}"
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/perf_reports/legacy_one_layer_id${ID}_ell${ELL}_$(date +%Y%m%d_%H%M%S)}"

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

pick_free_port() {
  python3 - "${THREADS}" "${BASE_PORT:-}" "${PORT_WINDOW:-}" <<'PY'
import random, socket, sys
threads = int(sys.argv[1])
requested = sys.argv[2].strip()
window_arg = sys.argv[3].strip()
window = int(window_arg) if window_arg else max(threads * 8 + 512, 1024)
lo, hi = 20000, 64000 - window
candidates = [int(requested)] if requested else [
    random.randint(lo, hi) for _ in range(2000)
]
for base in candidates:
    if base < lo or base > hi:
        raise SystemExit(f"base port {base} outside allowed range [{lo}, {hi}]")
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

variant="legacy_deg4"
out="${RUN_ROOT}/${variant}"
port="$(pick_free_port)"
mkdir -p "${out}/run" "${out}/secure_dump" "${out}/compare"
echo "[run] ${variant} port=${port}" | tee -a "${RUN_ROOT}/status.log"

common_env=(
  OMP_NUM_THREADS="${THREADS}"
  BLB_MPC_THREADS="${THREADS}"
  BLB_CKKS_REAL_WEIGHTS=1
  BLB_WEIGHTS_DIR="${WEIGHTS_DIR}"
  BLB_CKKS_WEIGHTS_DIR="${WEIGHTS_DIR}"
  BLB_CKKS_INPUT_DIR="${WEIGHTS_DIR}"
  BLB_CKKS_LABELS="${WEIGHTS_DIR}/labels.txt"
  BLB_CKKS_PREDS="${WEIGHTS_DIR}/preds.txt"
  BLB_CKKS_RUN_INFERENCE=1
  BLB_CKKS_NUM_LAYERS=1
  BLB_SKIP_HEAD=1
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
  BLB_OPT_HE12=0
  BLB_OPT_HE_BLOCK12=0
  BLB_BLOCK2_STRICT_GRAPH=0
  BLB_SOFTMAX_OPT_SCALE_PLAN=0
  BLB_BLOCK4_STRICT_GRAPH=0
  BLB_OPT_HE_BLOCK5=0
  BLB_BLOCK5_STRICT_GRAPH=0
)

(
  cd "${ROOT_DIR}"
  env "${common_env[@]}" \
    "${BIN}" r=1 p="${port}" nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
    > "${out}/run/alice.log" 2>&1
) &
alice_pid=$!

sleep 2
(
  cd "${ROOT_DIR}"
  env "${common_env[@]}" \
    "${BIN}" r=2 p="${port}" ip=127.0.0.1 nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
    > "${out}/run/bob.log" 2>&1
) &
bob_pid=$!

alice_status=0
bob_status=0
wait "${alice_pid}" || alice_status=$?
wait "${bob_pid}" || bob_status=$?
echo "${alice_status}" > "${out}/run/alice.exit"
echo "${bob_status}" > "${out}/run/bob.exit"
echo "[done] ${variant} alice=${alice_status} bob=${bob_status}" | tee -a "${RUN_ROOT}/status.log"
if [[ "${alice_status}" != "0" || "${bob_status}" != "0" ]]; then
  exit 1
fi

python3 "${ROOT_DIR}/scripts/compare_secure_step_trace.py" \
  --secure_dir "${out}/secure_dump" \
  --plain_dir "${RUN_ROOT}/plain_deg4" \
  --run_dir "${out}/run" \
  --out_dir "${out}/compare" \
  > "${out}/compare.log" 2>&1

echo "[ok] report root: ${RUN_ROOT}" | tee -a "${RUN_ROOT}/status.log"
