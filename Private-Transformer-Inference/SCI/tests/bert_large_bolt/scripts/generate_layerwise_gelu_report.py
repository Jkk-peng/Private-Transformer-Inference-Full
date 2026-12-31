#!/usr/bin/env python3
"""Generate a compact report for layer-wise GeLU secure inference runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


STEP_RE = re.compile(r"\[layer (\d+)\] step(\d+) (.*?) ([0-9.]+)s")
LAYER_END_RE = re.compile(r"===== Bert_ckks layer (\d+) : end \(([0-9.]+)s\)")
SCALE_RE = re.compile(
    r"\[BLB block5 scale plan\] strict=(\d+) layer=(\d+) "
    r"gelu_degree=(\d+) degree1_exact=(\d+) he_scale=2\^(\d+) "
    r"mpc_to_ckks=2\^(\d+).*ffn1_out_default=2\^(\d+)"
)


def read_text(path: Path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def parse_secure_log(text: str) -> dict:
    steps = []
    for m in STEP_RE.finditer(text):
        steps.append({
            "layer": int(m.group(1)),
            "step": int(m.group(2)),
            "name": m.group(3).strip(),
            "seconds": float(m.group(4)),
        })

    layer_times = [
        {"layer": int(m.group(1)), "seconds": float(m.group(2))}
        for m in LAYER_END_RE.finditer(text)
    ]
    gelu_plans = [
        {
            "layer": int(m.group(2)),
            "strict": int(m.group(1)),
            "degree": int(m.group(3)),
            "degree1_exact": int(m.group(4)),
            "he_scale": int(m.group(5)),
            "mpc_to_ckks_scale": int(m.group(6)),
            "ffn1_out_scale": int(m.group(7)),
        }
        for m in SCALE_RE.finditer(text)
    ]

    logits = []
    for idx in (0, 1):
        m = re.search(rf"logit\[{idx}\]\s*=\s*([-+0-9.eE]+)", text)
        logits.append(float(m.group(1)) if m else float("nan"))
    pred = -1
    m = re.search(r"> Predicted class =\s*(\d+)", text)
    if m:
        pred = int(m.group(1))
    label = -1
    m = re.search(r"> True label =\s*(\d+)", text)
    if m:
        label = int(m.group(1))
    probs = [float("nan"), float("nan")]
    m = re.search(r"> Probabilities:\s*\[([-+0-9.eE]+),\s*([-+0-9.eE]+)\]", text)
    if m:
        probs = [float(m.group(1)), float(m.group(2))]

    loop_seconds = float("nan")
    m = re.search(r">\s*12-layer loop done in\s*([0-9.]+)s", text)
    if m:
        loop_seconds = float(m.group(1))
    head_seconds = float("nan")
    m = re.search(r"> head wall time:\s*([0-9.]+)s", text)
    if m:
        head_seconds = float(m.group(1))
    comm = float("nan")
    rounds = float("nan")
    m = re.search(r"> end-to-end n_comm=([-+0-9.eE]+)\s+n_rounds=([-+0-9.eE]+)", text)
    if m:
        comm = float(m.group(1))
        rounds = float(m.group(2))
    return {
        "steps": steps,
        "layer_times": layer_times,
        "gelu_plans": gelu_plans,
        "logits": logits,
        "probs": probs,
        "pred": pred,
        "label": label,
        "loop_seconds": loop_seconds,
        "head_seconds": head_seconds,
        "comm": comm,
        "rounds": rounds,
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def fmt(x: float, nd: int = 3) -> str:
    if isinstance(x, float) and not math.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--plain_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--sample_id", type=int, required=True)
    p.add_argument("--config", required=True)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    plain_dir = Path(args.plain_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    secure = parse_secure_log(read_text(run_dir / "alice.log"))
    plain_summary_path = plain_dir / "plain_trace_summary.json"
    plain = json.loads(plain_summary_path.read_text()) if plain_summary_path.exists() else {}

    write_csv(out_dir / "secure_step_times.csv", secure["steps"],
              ["layer", "step", "name", "seconds"])
    write_csv(out_dir / "secure_layer_times.csv", secure["layer_times"],
              ["layer", "seconds"])
    write_csv(out_dir / "block5_gelu_plans.csv", secure["gelu_plans"],
              ["layer", "strict", "degree", "degree1_exact",
               "he_scale", "mpc_to_ckks_scale", "ffn1_out_scale"])
    outlier_rows = plain.get("gelu_outliers", [])
    write_csv(out_dir / "gelu_outliers.csv", outlier_rows,
              ["layer", "degree", "total", "gt_2p7", "lt_neg_2p7",
               "min", "max", "mean_abs", "max_abs"])

    plain_logits = [float(x) for x in plain.get("logits", [float("nan"), float("nan")])]
    secure_logits = secure["logits"]
    diffs = [
        secure_logits[i] - plain_logits[i]
        for i in range(min(len(secure_logits), len(plain_logits)))
        if math.isfinite(secure_logits[i]) and math.isfinite(plain_logits[i])
    ]
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs)) if diffs else float("nan")
    max_abs = max((abs(d) for d in diffs), default=float("nan"))
    total = secure["loop_seconds"] + secure["head_seconds"]

    md = []
    md.append("# Layer-wise GeLU Secure Inference Report\n")
    md.append(f"- sample id: `{args.sample_id}`")
    md.append(f"- secure run dir: `{run_dir}`")
    md.append(f"- plaintext trace dir: `{plain_dir}`")
    md.append(f"- config: `{args.config}`")
    md.append("")
    md.append("## Correctness")
    md.append("| item | value |")
    md.append("| --- | --- |")
    md.append(f"| secure logits | `{secure_logits}` |")
    md.append(f"| plaintext logits (same GeLU schedule) | `{plain_logits}` |")
    md.append(f"| secure probs | `{secure['probs']}` |")
    md.append(f"| secure/plain pred | `{secure['pred']}` / `{plain.get('pred', 'n/a')}` |")
    md.append(f"| true label | `{secure['label']}` |")
    md.append(f"| pred == plaintext | `{secure['pred'] == plain.get('pred')}` |")
    md.append(f"| pred == label | `{secure['pred'] == secure['label']}` |")
    md.append(f"| logit RMSE / max_abs | `{fmt(rmse, 6)}` / `{fmt(max_abs, 6)}` |")
    md.append("")
    md.append("## Runtime")
    md.append("| item | seconds |")
    md.append("| --- | ---: |")
    md.append(f"| 12-layer encoder loop | {fmt(secure['loop_seconds'], 3)} |")
    md.append(f"| MPC classification head | {fmt(secure['head_seconds'], 3)} |")
    md.append(f"| observed total (loop + head) | {fmt(total, 3)} |")
    md.append(f"| end-to-end comm bytes | {fmt(secure['comm'], 0)} |")
    md.append(f"| end-to-end rounds | {fmt(secure['rounds'], 0)} |")
    md.append("")
    md.append("## Block5 Layer-wise GeLU")
    md.append("| layer | degree | exact degree-1 graph | HE scale | MPC->CKKS | FFN1 out |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in secure["gelu_plans"]:
        md.append(
            f"| {row['layer']} | {row['degree']} | {row['degree1_exact']} | "
            f"2^{row['he_scale']} | 2^{row['mpc_to_ckks_scale']} | "
            f"2^{row['ffn1_out_scale']} |"
        )
    md.append("")
    md.append("## GeLU Input Outliers")
    md.append("| layer | degree | >2.7 | <-2.7 | min | max | mean_abs | max_abs |")
    md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in outlier_rows:
        md.append(
            f"| {row['layer']} | {row['degree']} | {row['gt_2p7']} | "
            f"{row['lt_neg_2p7']} | {fmt(row['min'], 4)} | "
            f"{fmt(row['max'], 4)} | {fmt(row['mean_abs'], 4)} | "
            f"{fmt(row['max_abs'], 4)} |"
        )
    md.append("")
    md.append("## Artifacts")
    md.append("- `secure_step_times.csv`")
    md.append("- `secure_layer_times.csv`")
    md.append("- `block5_gelu_plans.csv`")
    md.append("- `gelu_outliers.csv`")

    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    print(out_dir / "report.md")


if __name__ == "__main__":
    main()
