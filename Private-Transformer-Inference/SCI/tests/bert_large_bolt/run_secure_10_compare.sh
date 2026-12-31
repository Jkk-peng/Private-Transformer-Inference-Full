#!/usr/bin/env bash
set -u

BASE="${1:-/tmp/blb_secure_10_headfix_$(date +%Y%m%d_%H%M%S)}"
WEIGHTS="${BLB_WEIGHTS_DIR:-/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt}"
RUNNER="${BLB_FULL_CLASSIFY_RUNNER:-/tmp/run_blb_full_classify.sh}"
RESULTS="$BASE/results.tsv"
LOG="$BASE/batch.log"

mkdir -p "$BASE"

export BLB_HEAD_SCALE="${BLB_HEAD_SCALE:-13}"
export BLB_HEAD_POOL_WEIGHT_RAW_SCALE="${BLB_HEAD_POOL_WEIGHT_RAW_SCALE:-12}"
export BLB_HEAD_POOL_BIAS_RAW_SCALE="${BLB_HEAD_POOL_BIAS_RAW_SCALE:-24}"
export BLB_HEAD_CLASS_WEIGHT_RAW_SCALE="${BLB_HEAD_CLASS_WEIGHT_RAW_SCALE:-12}"
export BLB_HEAD_CLASS_BIAS_RAW_SCALE="${BLB_HEAD_CLASS_BIAS_RAW_SCALE:-24}"
export BLB_HEAD_TANH_LEGACY="${BLB_HEAD_TANH_LEGACY:-1}"

{
  echo "BASE=$BASE"
  echo "WEIGHTS=$WEIGHTS"
  echo "RUNNER=$RUNNER"
  echo "HEAD_SCALE=$BLB_HEAD_SCALE"
  echo "POOL_RAW_SCALE=w$BLB_HEAD_POOL_WEIGHT_RAW_SCALE,b$BLB_HEAD_POOL_BIAS_RAW_SCALE"
  echo "CLASS_RAW_SCALE=w$BLB_HEAD_CLASS_WEIGHT_RAW_SCALE,b$BLB_HEAD_CLASS_BIAS_RAW_SCALE"
  echo "START=$(date)"
} | tee "$LOG"

printf "id\tstatus\talice_status\tbob_status\tsecure_pred\tplain_pred\tlabel\tsecure_logit0\tsecure_logit1\tplain_logit0\tplain_logit1\trmse\tmax_abs\tpred_match_plain\tlabel_match\trun_dir\n" > "$RESULTS"

parse_one() {
  local sample_id="$1"
  local run_dir="$2"
  local status_code="$3"
  python3 - "$sample_id" "$run_dir" "$status_code" "$WEIGHTS" "$RESULTS" <<'PY'
import math
import re
import sys
from pathlib import Path

sample_id = int(sys.argv[1])
run_dir = Path(sys.argv[2])
status_code = int(sys.argv[3])
weights_dir = Path(sys.argv[4])
results = Path(sys.argv[5])

alice_status = ""
bob_status = ""
status_path = run_dir / "status.txt"
if status_path.exists():
    text = status_path.read_text(errors="ignore")
    m = re.search(r"ALICE_STATUS=(\d+)\s+BOB_STATUS=(\d+)", text)
    if m:
        alice_status, bob_status = m.group(1), m.group(2)

alice_log = ""
alice_path = run_dir / "alice.log"
if alice_path.exists():
    alice_log = alice_path.read_text(errors="ignore")

secure_logits = []
for idx in (0, 1):
    m = re.search(rf"logit\[{idx}\]\s*=\s*([-+0-9.eE]+)", alice_log)
    secure_logits.append(float(m.group(1)) if m else float("nan"))

m = re.search(r"> Predicted class =\s*(\d+)", alice_log)
secure_pred = int(m.group(1)) if m else -1

m = re.search(r"> True label =\s*(\d+)", alice_log)
label = int(m.group(1)) if m else -1
if label < 0:
    labels = [
        int(line.strip().split(",")[0])
        for line in (weights_dir / "labels.txt").read_text().splitlines()
        if line.strip()
    ]
    if sample_id < len(labels):
        label = labels[sample_id]

pred_lines = [
    line.strip()
    for line in (weights_dir / "preds.txt").read_text().splitlines()
    if line.strip()
]
plain_pred = -1
plain_logits = [float("nan"), float("nan")]
if sample_id < len(pred_lines):
    parts = [part.strip() for part in pred_lines[sample_id].split(",")]
    if len(parts) >= 3:
        plain_pred = int(parts[0])
        plain_logits = [float(parts[1]), float(parts[2])]

if all(math.isfinite(x) for x in secure_logits + plain_logits):
    diffs = [secure_logits[i] - plain_logits[i] for i in (0, 1)]
    rmse = math.sqrt(sum(d * d for d in diffs) / 2.0)
    max_abs = max(abs(d) for d in diffs)
else:
    rmse = float("nan")
    max_abs = float("nan")

pred_match_plain = int(secure_pred == plain_pred)
label_match = int(secure_pred == label)

line = (
    f"{sample_id}\t{status_code}\t{alice_status}\t{bob_status}\t"
    f"{secure_pred}\t{plain_pred}\t{label}\t"
    f"{secure_logits[0]:.10g}\t{secure_logits[1]:.10g}\t"
    f"{plain_logits[0]:.10g}\t{plain_logits[1]:.10g}\t"
    f"{rmse:.10g}\t{max_abs:.10g}\t"
    f"{pred_match_plain}\t{label_match}\t{run_dir}"
)
with results.open("a") as f:
    f.write(line + "\n")
print(line)
PY
}

for sample_id in $(seq 0 9); do
  port=$((13200 + sample_id * 2))
  run_dir="$BASE/id${sample_id}"
  mkdir -p "$run_dir"
  echo "$(date) start id=$sample_id port=$port run=$run_dir" | tee -a "$LOG"
  "$RUNNER" "$sample_id" "$port" "$run_dir" > "$run_dir/runner.log" 2>&1
  status_code=$?
  echo "$(date) finish id=$sample_id status=$status_code" | tee -a "$LOG"
  parse_one "$sample_id" "$run_dir" "$status_code" | tee -a "$LOG"
done

echo "DONE=$(date)" | tee -a "$LOG"
