#!/usr/bin/env python3
"""Generate performance report from BLB secure CKKS/MPC inference logs.

The script is intentionally dependency-free.  It parses the existing Alice
logs and emits CSV, Markdown, and simple SVG charts.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


STEP_LABELS = {
    1: "Block1 pre-QKV LN nonlinear (MPC rsqrt)",
    2: "Block2 LN part2 + QKV + QK^T",
    3: "Block3 softmax",
    4: "Block4 softmax*V + Wo + LN1 part1",
    5: "Block4/5 LN1 nonlinear (MPC rsqrt)",
    6: "Block5 LN1 part2 + FFN1 + GeLU poly",
    7: "Block5 GeLU nonlinear (MPC cmp/mux)",
    8: "FFN2 bridge + residual + next LN part1",
}

SUBEVENT_PATTERNS = [
    ("block2_reported", re.compile(r"^block 2 time:([0-9.eE+-]+)")),
    ("attention_part1", re.compile(r"^attention part1 time:([0-9.eE+-]+)")),
    ("attention_total", re.compile(r"^attention total time:([0-9.eE+-]+)")),
    ("softmax_power_exp", re.compile(r"^power_exp block 3 time:([0-9.eE+-]+)")),
    ("softmax_exp_data", re.compile(r"^exp_he data time:([0-9.eE+-]+)")),
    ("softmax_recip_lut", re.compile(r"^fix->recip_lut time:([0-9.eE+-]+)")),
    ("block4_reported", re.compile(r"^block 4 time:([0-9.eE+-]+)")),
    ("gelu_nonlinear_threaded", re.compile(r"^gelu time:([0-9.eE+-]+)")),
    ("head_wall", re.compile(r"^> head wall time: ([0-9.eE+-]+)s")),
]


def fnum(value: str | None, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def mean(values):
    values = [v for v in values if math.isfinite(v)]
    return statistics.mean(values) if values else float("nan")


def stdev(values):
    values = [v for v in values if math.isfinite(v)]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(x: float, ndigits: int = 3) -> str:
    if not math.isfinite(x):
        return ""
    return f"{x:.{ndigits}f}"


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def parse_log(sample_id: int, log_path: Path) -> dict:
    data = {
        "sample_id": sample_id,
        "steps": [],
        "subevents": [],
        "he_events": [],
        "conversions": [],
        "comm_checkpoints": [],
        "loop_seconds": float("nan"),
        "head_seconds": float("nan"),
        "end_comm_bytes": float("nan"),
        "end_rounds": float("nan"),
    }
    if not log_path.exists():
        return data

    current_layer = None
    last_context = ""
    step_re = re.compile(r"^\[layer (\d+)\] step(\d+) (.*?) ([0-9.eE+-]+)s$")
    loop_re = re.compile(r"^> 12-layer loop done in ([0-9.eE+-]+)s")
    end_re = re.compile(r"^> end-to-end n_comm=([0-9.eE+-]+) n_rounds=([0-9.eE+-]+)")
    comm_re = re.compile(r"should be 0! comm:([0-9]+), round:([0-9]+)")
    conv_re = re.compile(
        r"^in (mpc_to_ckks|ckks_to_mpc), .*bit(?:width|_out), s_in, s_out:"
        r".*?,([0-9]+),([0-9]+),([0-9]+)$"
    )
    mhp_re = re.compile(r"^\[(BLB [^\]]+)\].*time=([0-9.eE+-]+)s")
    kv_re = re.compile(r"(num_[a-z_]+)=([0-9]+)")

    for line in log_path.read_text(errors="ignore").splitlines():
        if line.startswith("===== Bert_ckks layer "):
            m = re.search(r"layer (\d+)", line)
            if m:
                current_layer = int(m.group(1))
        m = step_re.match(line)
        if m:
            layer = int(m.group(1))
            current_layer = layer
            step = int(m.group(2))
            seconds = float(m.group(4))
            data["steps"].append({
                "sample_id": sample_id,
                "layer": layer,
                "step": step,
                "step_label": STEP_LABELS.get(step, m.group(3)),
                "seconds": seconds,
            })
            last_context = f"step{step}"
            continue
        m = loop_re.match(line)
        if m:
            data["loop_seconds"] = float(m.group(1))
            continue
        m = end_re.match(line)
        if m:
            data["end_comm_bytes"] = float(m.group(1))
            data["end_rounds"] = float(m.group(2))
            continue
        for name, pat in SUBEVENT_PATTERNS:
            m = pat.match(line)
            if m:
                secs = float(m.group(1))
                data["subevents"].append({
                    "sample_id": sample_id,
                    "layer": "" if current_layer is None else current_layer,
                    "event": name,
                    "seconds": secs,
                })
                if name == "head_wall":
                    data["head_seconds"] = secs
                break
        m = mhp_re.match(line)
        if m:
            event = {
                "sample_id": sample_id,
                "layer": "" if current_layer is None else current_layer,
                "event": m.group(1),
                "seconds": float(m.group(2)),
            }
            for key, value in kv_re.findall(line):
                event[key] = int(value)
            data["he_events"].append(event)
            continue
        m = conv_re.match(line)
        if m:
            data["conversions"].append({
                "sample_id": sample_id,
                "layer": "" if current_layer is None else current_layer,
                "direction": m.group(1),
                "bitwidth_or_bit_out": int(m.group(2)),
                "s_in": int(m.group(3)),
                "s_out": int(m.group(4)),
            })
            continue
        m = comm_re.search(line)
        if m:
            context = "unknown"
            if "ln_part2_linear3_gelu_part1" in last_context:
                context = "entry_Block5_FFN1_GeLU_part1"
            elif current_layer is not None:
                context = "checkpoint_delta_since_previous_get_comm"
            data["comm_checkpoints"].append({
                "sample_id": sample_id,
                "layer": "" if current_layer is None else current_layer,
                "context": context,
                "comm_bytes_delta": int(m.group(1)),
                "rounds_delta": int(m.group(2)),
            })
            continue
        if line.startswith("in ln_part2_linear3_gelu_part1"):
            last_context = "ln_part2_linear3_gelu_part1"

    return data


def aggregate(rows: list[dict], group_fields: list[str], value_field: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(f, "") for f in group_fields)
        value = fnum(str(row.get(value_field, "")))
        if math.isfinite(value):
            groups[key].append(value)
    out = []
    for key, vals in sorted(groups.items()):
        item = {field: key[i] for i, field in enumerate(group_fields)}
        item.update({
            "count": len(vals),
            "avg_seconds": mean(vals),
            "std_seconds": stdev(vals),
            "min_seconds": min(vals),
            "max_seconds": max(vals),
            "sum_seconds": sum(vals),
        })
        out.append(item)
    return out


def svg_bar(path: Path, title: str, labels: list[str], values: list[float],
            x_label: str = "seconds", width: int = 920, row_h: int = 28) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    left = 255
    right = 40
    top = 48
    bottom = 45
    height = top + bottom + row_h * max(1, len(labels))
    vmax = max([v for v in values if math.isfinite(v)] or [1.0])
    scale_w = width - left - right
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;font-size:12px} .title{font-size:18px;font-weight:700}.axis{fill:#555}.bar{fill:#3b82f6}.grid{stroke:#ddd;stroke-width:1}</style>',
        f'<text class="title" x="{left}" y="26">{title}</text>',
    ]
    for i in range(6):
        x = left + scale_w * i / 5
        val = vmax * i / 5
        lines.append(f'<line class="grid" x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" y2="{height-bottom+5}"/>')
        lines.append(f'<text class="axis" x="{x-16:.1f}" y="{height-18}">{val:.0f}</text>')
    for idx, (label, value) in enumerate(zip(labels, values)):
        y = top + idx * row_h
        bar_w = 0 if not math.isfinite(value) else scale_w * value / vmax
        safe_label = label.replace("&", "&amp;").replace("<", "&lt;")
        lines.append(f'<text x="8" y="{y+17}">{safe_label}</text>')
        lines.append(f'<rect class="bar" x="{left}" y="{y+5}" width="{bar_w:.1f}" height="16" rx="2"/>')
        lines.append(f'<text x="{left+bar_w+5:.1f}" y="{y+17}">{value:.2f}</text>')
    lines.append(f'<text class="axis" x="{left + scale_w/2 - 24:.1f}" y="{height-4}">{x_label}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines))


def svg_grouped_bars(path: Path, title: str, labels: list[str],
                     series: list[tuple[str, list[float]]],
                     width: int = 980, height: int = 420) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    left, right, top, bottom = 60, 30, 50, 65
    plot_w, plot_h = width - left - right, height - top - bottom
    all_vals = [v for _, vals in series for v in vals if math.isfinite(v)]
    vmax = max(all_vals or [1.0])
    colors = ["#2563eb", "#16a34a", "#f97316", "#dc2626"]
    group_w = plot_w / max(1, len(labels))
    bar_w = group_w / (len(series) + 1)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;font-size:12px}.title{font-size:18px;font-weight:700}.grid{stroke:#ddd;stroke-width:1}.axis{stroke:#333;stroke-width:1}</style>',
        f'<text class="title" x="{left}" y="28">{title}</text>',
    ]
    for i in range(6):
        y = top + plot_h - plot_h * i / 5
        val = vmax * i / 5
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        lines.append(f'<text x="8" y="{y+4:.1f}">{val:.0f}</text>')
    lines.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}"/>')
    lines.append(f'<line class="axis" x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}"/>')
    for si, (name, vals) in enumerate(series):
        color = colors[si % len(colors)]
        lines.append(f'<rect x="{left + si*120}" y="{height-28}" width="14" height="14" fill="{color}"/>')
        lines.append(f'<text x="{left + si*120 + 20}" y="{height-16}">{name}</text>')
        for i, value in enumerate(vals):
            if not math.isfinite(value):
                continue
            x = left + i * group_w + (si + 0.5) * bar_w
            h = plot_h * value / vmax
            y = top + plot_h - h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.85:.1f}" height="{h:.1f}" fill="{color}"/>')
    for i, label in enumerate(labels):
        x = left + i * group_w + group_w / 2
        lines.append(f'<text text-anchor="middle" x="{x:.1f}" y="{top+plot_h+18}">{label}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines))


def make_report(args) -> None:
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = read_tsv(run_dir / "results.tsv")
    completed_ids = []
    for row in results:
        if row.get("status") == "0" and row.get("alice_status") == "0" and row.get("bob_status") == "0":
            try:
                completed_ids.append(int(row["id"]))
            except Exception:
                pass
    completed_ids = sorted(set(completed_ids))

    parsed = [parse_log(i, run_dir / f"id{i}" / "alice.log") for i in completed_ids]
    step_rows = [r for p in parsed for r in p["steps"]]
    subevent_rows = [r for p in parsed for r in p["subevents"]]
    he_rows = [r for p in parsed for r in p["he_events"]]
    conversion_rows = [r for p in parsed for r in p["conversions"]]
    comm_checkpoint_rows = [r for p in parsed for r in p["comm_checkpoints"]]

    result_by_id = {int(row["id"]): row for row in results if row.get("id", "").isdigit()}
    sample_rows = []
    for p in parsed:
        sid = p["sample_id"]
        r = result_by_id.get(sid, {})
        sample_rows.append({
            "id": sid,
            "loop_seconds": p["loop_seconds"],
            "head_seconds": p["head_seconds"],
            "total_seconds_observed": (
                p["loop_seconds"] + p["head_seconds"]
                if math.isfinite(p["loop_seconds"]) and math.isfinite(p["head_seconds"])
                else float("nan")
            ),
            "end_comm_bytes": p["end_comm_bytes"],
            "end_comm_gib": p["end_comm_bytes"] / (1024 ** 3) if math.isfinite(p["end_comm_bytes"]) else float("nan"),
            "end_rounds": p["end_rounds"],
            "rmse": fnum(r.get("rmse")),
            "max_abs": fnum(r.get("max_abs")),
            "secure_pred": r.get("secure_pred", ""),
            "plain_pred": r.get("plain_pred", ""),
            "label": r.get("label", ""),
            "pred_match_plain": r.get("pred_match_plain", ""),
            "label_match": r.get("label_match", ""),
        })

    step_agg = aggregate(step_rows, ["step", "step_label"], "seconds")
    subevent_agg = aggregate(subevent_rows, ["event"], "seconds")
    he_agg = aggregate(he_rows, ["event"], "seconds")
    conversion_agg = []
    conv_groups = defaultdict(int)
    for row in conversion_rows:
        conv_groups[(row["direction"], row["bitwidth_or_bit_out"], row["s_in"], row["s_out"])] += 1
    for key, count in sorted(conv_groups.items()):
        conversion_agg.append({
            "direction": key[0],
            "bitwidth_or_bit_out": key[1],
            "s_in": key[2],
            "s_out": key[3],
            "count": count,
            "per_completed_sample_avg": count / max(1, len(completed_ids)),
        })

    write_csv(out_dir / "per_sample_summary.csv", sample_rows, [
        "id", "loop_seconds", "head_seconds", "total_seconds_observed",
        "end_comm_bytes", "end_comm_gib", "end_rounds",
        "rmse", "max_abs", "secure_pred", "plain_pred", "label",
        "pred_match_plain", "label_match",
    ])
    write_csv(out_dir / "per_layer_steps.csv", step_rows, [
        "sample_id", "layer", "step", "step_label", "seconds",
    ])
    write_csv(out_dir / "step_time_aggregate.csv", step_agg, [
        "step", "step_label", "count", "avg_seconds", "std_seconds",
        "min_seconds", "max_seconds", "sum_seconds",
    ])
    write_csv(out_dir / "mpc_subevent_times.csv", subevent_rows, [
        "sample_id", "layer", "event", "seconds",
    ])
    write_csv(out_dir / "mpc_subevent_aggregate.csv", subevent_agg, [
        "event", "count", "avg_seconds", "std_seconds",
        "min_seconds", "max_seconds", "sum_seconds",
    ])
    he_fields = sorted(set().union(*(row.keys() for row in he_rows))) if he_rows else [
        "sample_id", "layer", "event", "seconds",
    ]
    write_csv(out_dir / "he_kernel_events.csv", he_rows, he_fields)
    write_csv(out_dir / "he_kernel_aggregate.csv", he_agg, [
        "event", "count", "avg_seconds", "std_seconds",
        "min_seconds", "max_seconds", "sum_seconds",
    ])
    write_csv(out_dir / "conversion_counts.csv", conversion_agg, [
        "direction", "bitwidth_or_bit_out", "s_in", "s_out",
        "count", "per_completed_sample_avg",
    ])
    write_csv(out_dir / "comm_round_checkpoints.csv", comm_checkpoint_rows, [
        "sample_id", "layer", "context", "comm_bytes_delta", "rounds_delta",
    ])

    # Charts.
    step_agg_sorted = sorted(step_agg, key=lambda r: int(r["step"]))
    svg_bar(
        out_dir / "chart_avg_step_time.svg",
        "Average Time By Driver Step",
        [f"step{r['step']} {r['step_label']}" for r in step_agg_sorted],
        [r["avg_seconds"] for r in step_agg_sorted],
    )
    svg_bar(
        out_dir / "chart_total_time_by_sample.svg",
        "Total Observed Time By Completed Sample",
        [f"id{r['id']}" for r in sample_rows],
        [r["total_seconds_observed"] for r in sample_rows],
    )
    svg_grouped_bars(
        out_dir / "chart_quality_by_sample.svg",
        "Logit Error By Completed Sample",
        [f"id{r['id']}" for r in sample_rows],
        [
            ("RMSE", [r["rmse"] for r in sample_rows]),
            ("max_abs", [r["max_abs"] for r in sample_rows]),
        ],
        height=380,
    )
    svg_grouped_bars(
        out_dir / "chart_comm_rounds_by_sample.svg",
        "Communication And Rounds By Completed Sample",
        [f"id{r['id']}" for r in sample_rows],
        [
            ("GiB", [r["end_comm_gib"] for r in sample_rows]),
            ("rounds/500", [r["end_rounds"] / 500.0 for r in sample_rows]),
        ],
        height=380,
    )
    top_subevents = sorted(subevent_agg, key=lambda r: r["avg_seconds"], reverse=True)[:12]
    svg_bar(
        out_dir / "chart_avg_subevent_time.svg",
        "Average Time By Parsed Sub-Event",
        [r["event"] for r in top_subevents],
        [r["avg_seconds"] for r in top_subevents],
    )

    # Markdown report.
    total_times = [r["total_seconds_observed"] for r in sample_rows]
    loop_times = [r["loop_seconds"] for r in sample_rows]
    head_times = [r["head_seconds"] for r in sample_rows]
    comms = [r["end_comm_gib"] for r in sample_rows]
    rounds = [r["end_rounds"] for r in sample_rows]
    pred_ok = sum(str(r["pred_match_plain"]) == "1" for r in sample_rows)
    label_ok = sum(str(r["label_match"]) == "1" for r in sample_rows)

    md = []
    md.append("# BLB Secure CKKS/MPC Inference Performance Report\n")
    md.append(f"- Run directory: `{run_dir}`")
    md.append(f"- Completed samples included: `{len(completed_ids)}` ({', '.join(map(str, completed_ids))})")
    md.append(f"- Output directory: `{out_dir}`")
    md.append("- Scope: parsed from Alice logs plus `results.tsv`; incomplete samples are excluded.\n")
    md.append("## Summary\n")
    md.append("| metric | value |")
    md.append("|---|---:|")
    md.append(f"| secure pred == plaintext pred | {pred_ok}/{len(sample_rows)} |")
    md.append(f"| secure pred == label | {label_ok}/{len(sample_rows)} |")
    md.append(f"| avg loop time (12 encoder layers) | {fmt(mean(loop_times), 2)} s |")
    md.append(f"| avg head time | {fmt(mean(head_times), 2)} s |")
    md.append(f"| avg total observed time | {fmt(mean(total_times), 2)} s |")
    md.append(f"| avg communication | {fmt(mean(comms), 2)} GiB |")
    md.append(f"| avg rounds | {fmt(mean(rounds), 0)} |")
    md.append("")

    md.append("## Per-Sample Quality And Cost\n")
    md.append("| id | total_s | loop_s | head_s | comm_GiB | rounds | rmse | max_abs | secure/plain | label |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sample_rows:
        md.append(
            f"| {r['id']} | {fmt(r['total_seconds_observed'], 2)} | "
            f"{fmt(r['loop_seconds'], 2)} | {fmt(r['head_seconds'], 2)} | "
            f"{fmt(r['end_comm_gib'], 2)} | {fmt(r['end_rounds'], 0)} | "
            f"{fmt(r['rmse'], 6)} | {fmt(r['max_abs'], 5)} | "
            f"{r['secure_pred']}/{r['plain_pred']} | {r['label']} |"
        )
    md.append("")

    md.append("## Average Time By Driver Step\n")
    md.append("| step | component | avg_s | std_s | min_s | max_s | count |")
    md.append("|---:|---|---:|---:|---:|---:|---:|")
    for r in step_agg_sorted:
        md.append(
            f"| {r['step']} | {r['step_label']} | {fmt(r['avg_seconds'], 3)} | "
            f"{fmt(r['std_seconds'], 3)} | {fmt(r['min_seconds'], 3)} | "
            f"{fmt(r['max_seconds'], 3)} | {r['count']} |"
        )
    md.append("")

    md.append("## Parsed MPC / Conversion Sub-Events\n")
    md.append("| event | avg_s | std_s | min_s | max_s | count |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for r in sorted(subevent_agg, key=lambda x: x["avg_seconds"], reverse=True):
        md.append(
            f"| {r['event']} | {fmt(r['avg_seconds'], 3)} | "
            f"{fmt(r['std_seconds'], 3)} | {fmt(r['min_seconds'], 3)} | "
            f"{fmt(r['max_seconds'], 3)} | {r['count']} |"
        )
    md.append("")

    md.append("## Communication / Rounds Notes\n")
    md.append(
        "The current binary prints exact end-to-end communication and round "
        "counts at final output.  It also prints some `get_comm()` checkpoint "
        "deltas at internal MPC boundaries, but not a complete entry/exit pair "
        "for every block.  Therefore this report keeps exact total communication "
        "in `per_sample_summary.csv` and stores raw checkpoint deltas in "
        "`comm_round_checkpoints.csv` instead of pretending they are full per-block costs."
    )
    md.append("")

    md.append("## Generated Files\n")
    for name in [
        "per_sample_summary.csv",
        "per_layer_steps.csv",
        "step_time_aggregate.csv",
        "mpc_subevent_times.csv",
        "mpc_subevent_aggregate.csv",
        "he_kernel_events.csv",
        "he_kernel_aggregate.csv",
        "conversion_counts.csv",
        "comm_round_checkpoints.csv",
        "chart_avg_step_time.svg",
        "chart_avg_subevent_time.svg",
        "chart_total_time_by_sample.svg",
        "chart_comm_rounds_by_sample.svg",
        "chart_quality_by_sample.svg",
    ]:
        md.append(f"- `{name}`")
    md.append("")
    (out_dir / "performance_report.md").write_text("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    make_report(args)


if __name__ == "__main__":
    main()
