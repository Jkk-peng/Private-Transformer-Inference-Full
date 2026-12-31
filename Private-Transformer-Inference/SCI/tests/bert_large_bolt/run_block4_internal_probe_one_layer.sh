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
RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/perf_reports/block4_internal_probe_id${ID}_ell${ELL}_$(date +%Y%m%d_%H%M%S)}"
PLAIN_REFERENCE_MODE="${PLAIN_REFERENCE_MODE:-fixed}"
PLAIN_REAL_GELU="${PLAIN_REAL_GELU:-exact}"
PLAIN_DIR_NAME="${PLAIN_DIR_NAME:-plain_deg4}"
if [[ "${PLAIN_REFERENCE_MODE}" == "real" && "${PLAIN_DIR_NAME}" == "plain_deg4" ]]; then
  PLAIN_DIR_NAME="plain_real"
fi

mkdir -p "${RUN_ROOT}"
echo "run_root=${RUN_ROOT}" | tee "${RUN_ROOT}/status.log"
echo "sample_id=${ID} ell=${ELL} threads=${THREADS}" | tee -a "${RUN_ROOT}/status.log"
echo "plain_reference_mode=${PLAIN_REFERENCE_MODE} plain_dir=${PLAIN_DIR_NAME}" | tee -a "${RUN_ROOT}/status.log"

python3 "${ROOT_DIR}/scripts/dump_plain_step_trace.py" \
  --repo_root "${REPO_ROOT}" \
  --weights_dir "${WEIGHTS_DIR}" \
  --sample_id "${ID}" \
  --reference_mode "${PLAIN_REFERENCE_MODE}" \
  --real_gelu "${PLAIN_REAL_GELU}" \
  --out_dir "${RUN_ROOT}/${PLAIN_DIR_NAME}" \
  > "${RUN_ROOT}/${PLAIN_DIR_NAME}.log" 2>&1

pick_free_port() {
  python3 - "${THREADS}" <<'PY'
import random, socket, sys
threads = int(sys.argv[1])
max_threads = 64
offsets = [0]
offsets += [1 + i for i in range(max_threads)]
offsets += [1 + 1000 + i for i in range(max_threads)]
offsets += [1 + 2000 + i for i in range(max_threads)]
lo, hi = 22000, 56000 - max(offsets) - 1
for _ in range(2000):
    base = random.randint(lo, hi)
    sockets = []
    try:
        for off in offsets:
            port = base + off
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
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
  port="${RUN_PORT:-}"
  if [[ -z "${port}" ]]; then
    port="$(pick_free_port)"
  fi
  mkdir -p \
    "${out}/run" \
    "${out}/secure_dump" \
    "${out}/compare" \
    "${out}/block4_result" \
    "${out}/block4_inputs" \
    "${out}/block4_stage" \
    "${out}/block4_col_major" \
    "${out}/block4_linear2_input" \
    "${out}/block4_wo" \
    "${out}/block4_post_residual"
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
    BLB_BLOCK4_RESULT_DUMP_DIR="${out}/block4_result"
    BLB_BLOCK4_INPUT_DUMP_DIR="${out}/block4_inputs"
    BLB_BLOCK4_STAGE_DUMP_DIR="${out}/block4_stage"
    BLB_BLOCK4_COL_MAJOR_DUMP_DIR="${out}/block4_col_major"
    BLB_BLOCK4_REORDER_DUMP_DIR="${out}/block4_linear2_input"
    BLB_BLOCK4_WO_DUMP_DIR="${out}/block4_wo"
    BLB_BLOCK4_POST_RESIDUAL_DUMP_DIR="${out}/block4_post_residual"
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
  )

  (
    cd "${ROOT_DIR}"
    env "${common_env[@]}" "$@" \
      "${BIN}" r=1 p="${port}" nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
      > "${out}/run/alice.log" 2>&1
  ) &
  local alice_pid=$!

  if [[ "${BOB_WAIT_FOR_LISTEN:-1}" != "0" ]]; then
    local wait_timeout="${BOB_START_TIMEOUT:-900}"
    local waited=0
    while kill -0 "${alice_pid}" 2>/dev/null; do
      if ss -ltn "sport = :${port}" 2>/dev/null | grep -q LISTEN; then
        break
      fi
      if (( waited >= wait_timeout )); then
        echo "[error] ${variant} Alice did not listen on ${port} within ${wait_timeout}s" | tee -a "${RUN_ROOT}/status.log"
        break
      fi
      sleep 1
      waited=$((waited + 1))
    done
  else
    sleep "${BOB_START_DELAY:-2}"
  fi
  if ! kill -0 "${alice_pid}" 2>/dev/null; then
    local alice_status=0
    wait "${alice_pid}" || alice_status=$?
    echo "${alice_status}" > "${out}/run/alice.exit"
    echo "not_started" > "${out}/run/bob.exit"
    echo "[done] ${variant} alice=${alice_status} bob=not_started" | tee -a "${RUN_ROOT}/status.log"
    return 1
  fi
  (
    cd "${ROOT_DIR}"
    env "${common_env[@]}" "$@" \
      "${BIN}" r=2 p="${port}" ip="${BLB_PEER_IP:-127.0.0.1}" nt="${THREADS}" path="${DATASET_DIR}" id="${ID}" \
      > "${out}/run/bob.log" 2>&1
  ) &
  local bob_pid=$!

  local alice_status=0
  local bob_status=0
  wait "${alice_pid}" || alice_status=$?
  if [[ "${alice_status}" != "0" ]]; then
    kill "${bob_pid}" 2>/dev/null || true
    pkill -f "ckks_bert_large_main r=2 p=${port}" 2>/dev/null || true
  fi
  wait "${bob_pid}" || bob_status=$?
  if [[ "${bob_status}" != "0" ]]; then
    kill "${alice_pid}" 2>/dev/null || true
    pkill -f "ckks_bert_large_main r=1 p=${port}" 2>/dev/null || true
  fi
  echo "${alice_status}" > "${out}/run/alice.exit"
  echo "${bob_status}" > "${out}/run/bob.exit"
  echo "[done] ${variant} alice=${alice_status} bob=${bob_status}" | tee -a "${RUN_ROOT}/status.log"
  if [[ "${alice_status}" != "0" || "${bob_status}" != "0" ]]; then
    return 1
  fi

  python3 "${ROOT_DIR}/scripts/compare_secure_step_trace.py" \
    --secure_dir "${out}/secure_dump" \
    --plain_dir "${RUN_ROOT}/${PLAIN_DIR_NAME}" \
    --run_dir "${out}/run" \
    --out_dir "${out}/compare" \
    > "${out}/compare/compare.stdout.log" 2> "${out}/compare/compare.stderr.log"
}

variants=()
failed_variants=()

want_variant() {
  local name="$1"
  if [[ -z "${RUN_ONLY_VARIANTS:-}" ]]; then
    return 0
  fi
  local normalized="${RUN_ONLY_VARIANTS//,/ }"
  local item
  for item in ${normalized}; do
    if [[ "${item}" == "${name}" ]]; then
      return 0
    fi
  done
  return 1
}

if want_variant legacy_deg4; then
if run_variant legacy_deg4 \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=0 \
  BLB_OPT_HE_BLOCK12=0 \
  BLB_BLOCK2_STRICT_GRAPH=0 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=0 \
  BLB_BLOCK4_STRICT_GRAPH=0 \
  BLB_OPT_HE_BLOCK5=0 \
  BLB_BLOCK5_STRICT_GRAPH=0; then
  :
else
  failed_variants+=(legacy_deg4)
fi
variants+=(legacy_deg4)
fi

if want_variant heopt_old_block4; then
if run_variant heopt_old_block4 \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=0 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1; then
  :
else
  failed_variants+=(heopt_old_block4)
fi
variants+=(heopt_old_block4)
fi

if want_variant current_v24_user_graph; then
if run_variant current_v24_user_graph \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1; then
  :
else
  failed_variants+=(current_v24_user_graph)
fi
variants+=(current_v24_user_graph)
fi

if want_variant current_v24_diag_rescale_after; then
if run_variant current_v24_diag_rescale_after \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1; then
  :
else
  failed_variants+=(current_v24_diag_rescale_after)
fi
variants+=(current_v24_diag_rescale_after)
fi

if want_variant v35_fig2_attn77; then
if run_variant v35_fig2_attn77 \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1 \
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
  BLB_BLOCK4_LN_VAR_OUT_SCALE=34; then
  :
else
  failed_variants+=(v35_fig2_attn77)
fi
variants+=(v35_fig2_attn77)
fi

if want_variant v35_fig2_validmask; then
if run_variant v35_fig2_validmask \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1 \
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
  BLB_BLOCK4_LN_VAR_OUT_SCALE=34 \
  BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK=1 \
  BLB_BLOCK4_V_VALID_LANE_MASK=1 \
  BLB_BLOCK4_VALID_LANE_MASK_NORESCALE=1 \
  BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE=0; then
  :
else
  failed_variants+=(v35_fig2_validmask)
fi
variants+=(v35_fig2_validmask)
fi

if false && want_variant heopt_v35_new_block4_fused; then
if run_variant heopt_v35_new_block4_fused \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1 \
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
  BLB_BLOCK4_LN_VAR_OUT_SCALE=34 \
  BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK=1 \
  BLB_BLOCK4_V_VALID_LANE_MASK=1 \
  BLB_BLOCK4_VALID_LANE_MASK_NORESCALE=1 \
  BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE=0 \
  BLB_BLOCK4_DUMMY_PAD_LANES=1 \
  BLB_BLOCK4_FUSED_DIAG_WO=1 \
  BLB_BLOCK4_FUSED_WO_ROT_SIGN=-1; then
  :
else
  failed_variants+=(heopt_v35_new_block4_fused)
fi
variants+=(heopt_v35_new_block4_fused)
fi

if false && want_variant heopt_v24_old_block4_fused; then
if run_variant heopt_v24_old_block4_fused \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1 \
  BLB_BLOCK4_HIGH_V_GRAPH=0 \
  BLB_BLOCK4_V_DIRECT_SCALE=24 \
  BLB_BLOCK4_V_SOURCE_MASK_SCALE=15 \
  BLB_BLOCK4_FINAL_OUT_SCALE=31 \
  BLB_BLOCK4_PRODUCT_RESCALE_DROP=57 \
  BLB_BLOCK4_PLACEMENT_MASK_SCALE=14 \
  BLB_BLOCK4_WO_WEIGHT_SCALE=22 \
  BLB_BLOCK4_RESIDUAL_SCALE=67 \
  BLB_BLOCK4_LN_MEAN_PT_SCALE=20 \
  BLB_BLOCK4_LN_MEAN_OUT_SCALE=31 \
  BLB_BLOCK4_LN_SQUARE_RESCALE=0 \
  BLB_BLOCK4_LN_SQUARE_OUT_SCALE=62 \
  BLB_BLOCK4_LN_VAR_PT_SCALE=20 \
  BLB_BLOCK4_LN_VAR_RESCALE=1 \
  BLB_BLOCK4_LN_VAR_OUT_SCALE=28 \
  BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK=1 \
  BLB_BLOCK4_V_VALID_LANE_MASK=1 \
  BLB_BLOCK4_VALID_LANE_MASK_NORESCALE=1 \
  BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE=0 \
  BLB_BLOCK4_DUMMY_PAD_LANES=1 \
  BLB_BLOCK4_FUSED_DIAG_WO=1 \
  BLB_BLOCK4_FUSED_WO_ROT_SIGN=-1; then
  :
else
  failed_variants+=(heopt_v24_old_block4_fused)
fi
variants+=(heopt_v24_old_block4_fused)
fi

if want_variant v35_fig2_safemask; then
if run_variant v35_fig2_safemask \
  BLB_GELU_DEGREE=4 \
  BLB_OPT_HE12=1 \
  BLB_OPT_HE_BLOCK12=1 \
  BLB_BLOCK2_STRICT_GRAPH=1 \
  BLB_SOFTMAX_OPT_SCALE_PLAN=1 \
  BLB_BLOCK4_STRICT_GRAPH=1 \
  BLB_OPT_HE_BLOCK5=1 \
  BLB_BLOCK5_STRICT_GRAPH=1 \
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
  BLB_BLOCK4_LN_VAR_OUT_SCALE=34 \
  BLB_BLOCK4_SAFE_VALID_LANE_MASK=1 \
  BLB_BLOCK4_SAFE_VALID_LANE_MASK_SCALE=20; then
  :
else
  failed_variants+=(v35_fig2_safemask)
fi
variants+=(v35_fig2_safemask)
fi
if (( ${#failed_variants[@]} > 0 )); then
  printf '[warn] failed variants: %s\n' "${failed_variants[*]}" | tee -a "${RUN_ROOT}/status.log"
fi

python3 - "${RUN_ROOT}" "${PLAIN_DIR_NAME}" "${variants[@]}" <<'PY'
import csv
import math
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
plain_dir_name = sys.argv[2]
variants = sys.argv[3:]
if not variants:
    variants = ["legacy_deg4", "heopt_old_block4", "current_v24_user_graph",
                "current_v24_diag_rescale_after", "v35_fig2_attn77",
                "v35_fig2_safemask"]

def load_values(path: pathlib.Path):
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line))
    return vals

def concat_prefix(dir_path: pathlib.Path, prefix: str):
    def key(p):
        m = re.search(r"_(\d+)\.txt$", p.name)
        return int(m.group(1)) if m else 10**9
    vals = []
    for path in sorted(dir_path.glob(prefix + "_*.txt"), key=key):
        vals.extend(load_values(path))
    return vals

def stats(a, b):
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    if n == 0:
        return "", "", "", "", "", 0
    ma = sum(a) / n
    mb = sum(b) / n
    da = [x - ma for x in a]
    db = [x - mb for x in b]
    va = sum(x*x for x in da)
    vb = sum(x*x for x in db)
    corr = sum(x*y for x, y in zip(da, db)) / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
    diff = [x - y for x, y in zip(a, b)]
    rmse = math.sqrt(sum(x*x for x in diff) / n)
    max_abs = max(abs(x) for x in diff)
    return corr, rmse, max_abs, max(abs(x) for x in a), max(abs(x) for x in b), n

def fmt_cell(value, digits=6):
    if value == "" or value is None:
        return ""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(x):
        return str(x)
    return f"{x:.{digits}g}"

plain = root / plain_dir_name
plain_files = {
    "softmax_mhp": plain / "L0_step4_INTERNAL_softmax_mhp.txt",
    "vt_mhp": plain / "L0_step4_INTERNAL_vt_mhp.txt",
    "attention_res_to_Wo_input": plain / "L0_step4_INTERNAL_attention_res.txt",
    "attention_res_diag": plain / "L0_step4_INTERNAL_attention_res_diag.txt",
    "attention_res_colhead": plain / "L0_step4_INTERNAL_attention_res_colhead.txt",
    "Wo_pre_residual": plain / "L0_step4_INTERNAL_wo_pre_residual.txt",
    "post_residual_pre_LN": plain / "L0_step4_INTERNAL_pre_ln.txt",
}
secure_specs = [
    ("mpc2ckks_softmax_input_vs_softmax_mhp",
     "block4_inputs", "block4_mpc2ckks_softmax_input",
     "softmax_mhp"),
    ("mpc2ckks_v_input_vs_vt_mhp",
     "block4_inputs", "block4_mpc2ckks_v_input",
     "vt_mhp"),
    ("softmax_v_diag_vs_attention_res_diag",
     "block4_result", "block4_step4_result",
     "attention_res_diag"),
    ("diag_to_col_full_vs_attention_res_colhead",
     "block4_col_major", "block4_col_major",
     "attention_res_colhead"),
    ("linear2_input_vs_attention_res",
     "block4_linear2_input", "block4_linear2_input",
     "attention_res_colhead"),
    ("Wo_pre_residual",
     "block4_wo", "block4_wo_output",
     "Wo_pre_residual"),
    ("post_residual_pre_LN",
     "block4_post_residual", "block4_post_residual",
     "post_residual_pre_LN"),
]

with (root / "block4_internal_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "signal", "corr", "rmse", "max_abs",
                "secure_abs_max", "plain_abs_max", "n"])
    for variant in variants:
        vroot = root / variant
        for name, dump_dir, prefix, plain_key in secure_specs:
            sec = concat_prefix(vroot / dump_dir, prefix)
            pl = load_values(plain_files[plain_key])
            w.writerow([variant, name, *stats(sec, pl)])

with (root / "block4_out_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "signal", "corr", "rmse", "max_abs",
                "secure_abs_max", "plain_abs_max"])
    wanted = [
        "L0_step2_OUT_packed_V.txt",
        "L0_step3_OUT_softmax_qk_.txt",
        "L0_step4_OUT_x_flat_avg.txt",
        "L0_step4_OUT_sigma_flat.txt",
    ]
    for variant in variants:
        stats_csv = root / variant / "compare" / "step_error_stats.csv"
        if not stats_csv.exists():
            for sig in wanted:
                w.writerow([variant, sig, "", "", "", "", ""])
            continue
        rows = {r.get("name") or r.get("file"): r
                for r in csv.DictReader(stats_csv.open())}
        for sig in wanted:
            r = rows.get(sig)
            if r:
                w.writerow([variant, sig, r.get("corr"), r.get("rmse"),
                            r.get("max_abs"), r.get("secure_abs_max"),
                            r.get("plain_abs_max")])

with (root / "block4_stage_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "stage_file", "scale_log", "abs_max", "mean", "n"])
    for variant in variants:
        stage_dir = root / variant / "block4_stage"
        if not stage_dir.exists():
            continue
        for path in sorted(stage_dir.glob("block4_step4_*.txt")):
            vals = load_values(path)
            scale_log = ""
            try:
                header = path.open().readline()
                m = re.search(r"scale_log=([-+0-9.eE]+)", header)
                if m:
                    scale_log = m.group(1)
            except OSError:
                pass
            if vals:
                w.writerow([variant, path.name, scale_log,
                            max(abs(x) for x in vals),
                            sum(vals) / len(vals), len(vals)])
            else:
                w.writerow([variant, path.name, scale_log, "", "", 0])

with (root / "report.md").open("w") as f:
    f.write("# Block4 V-scale / internal probe\n\n")
    f.write(f"- sample id: `{root.name}`\n")
    f.write("- variants: `" + "`, `".join(variants) + "`\n\n")
    f.write("## Internal comparison\n\n")
    f.write("| variant | signal | corr | rmse | max_abs | secure_abs_max | plain_abs_max |\n")
    f.write("|---|---:|---:|---:|---:|---:|---:|\n")
    for r in csv.DictReader((root / "block4_internal_summary.csv").open()):
        f.write("| {variant} | {signal} | {corr} | {rmse} | {max_abs} | {secure_abs_max} | {plain_abs_max} |\n".format(
            variant=r["variant"],
            signal=r["signal"],
            corr=fmt_cell(r["corr"]),
            rmse=fmt_cell(r["rmse"]),
            max_abs=fmt_cell(r["max_abs"]),
            secure_abs_max=fmt_cell(r["secure_abs_max"]),
            plain_abs_max=fmt_cell(r["plain_abs_max"]),
        ))
    f.write("\n## Public OUT comparison\n\n")
    f.write("| variant | signal | corr | rmse | max_abs |\n")
    f.write("|---|---:|---:|---:|---:|\n")
    for r in csv.DictReader((root / "block4_out_summary.csv").open()):
        f.write("| {variant} | {signal} | {corr} | {rmse} | {max_abs} |\n".format(
            variant=r["variant"],
            signal=r["signal"],
            corr=fmt_cell(r["corr"]),
            rmse=fmt_cell(r["rmse"]),
            max_abs=fmt_cell(r["max_abs"]),
        ))
    f.write("\n## HE stage magnitude summary\n\n")
    f.write("| variant | stage | scale_log | abs_max | mean |\n")
    f.write("|---|---:|---:|---:|---:|\n")
    for r in csv.DictReader((root / "block4_stage_summary.csv").open()):
        f.write("| {variant} | {stage_file} | {scale_log} | {abs_max} | {mean} |\n".format(
            variant=r["variant"],
            stage_file=r["stage_file"],
            scale_log=r["scale_log"],
            abs_max=fmt_cell(r["abs_max"]),
            mean=fmt_cell(r["mean"]),
        ))
print(root / "block4_internal_summary.csv")
print(root / "block4_out_summary.csv")
print(root / "block4_stage_summary.csv")
print(root / "report.md")
PY

echo "[ok] report root: ${RUN_ROOT}" | tee -a "${RUN_ROOT}/status.log"
