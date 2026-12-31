#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


VARIANTS = ["legacy", "optimized"]
STEP_TO_BLOCK = {
    "step8": "Block1",
    "step2": "Block2",
    "step3": "Block3",
    "step4": "Block4",
    "step6": "Block5_HE_poly",
    "step7": "Block5_output",
}
PERF_STEPS = {
    "Block1": "step8",
    "Block2": "step2",
    "Block3": "step3",
    "Block4": "step4",
    "Block5_HE_poly": "step6",
    "Block5_total_to_output": "step6+step7",
}
BOUNDARY_FILES = {
    "Block1": [
        "L0_step8_OUT_x_flat_avg.txt",
        "L0_step8_OUT_sigma_flat.txt",
    ],
    "Block2": [
        "L0_step2_OUT_LNpart2_residual.txt",
        "L0_step2_OUT_packed_V.txt",
        "L0_step2_OUT_qkv_0___Q_row_0_.txt",
    ],
    "Block3": [
        "L0_step3_OUT_softmax_qk_.txt",
    ],
    "Block4": [
        "L0_step4_OUT_x_flat_avg.txt",
        "L0_step4_OUT_sigma_flat.txt",
    ],
    "Block5_HE_poly": [
        "L0_step6_OUT_x_array.txt",
        "L0_step6_OUT_ffn_residual.txt",
    ],
    "Block5_output": [
        "L0_step7_OUT_post_gelu.txt",
    ],
}
PASS_THRESHOLDS = [1.0, 5.0, 10.0]
STEP_DOMAIN = {
    "step8": "HE Block1 bridge",
    "step2": "HE Block2",
    "step3": "Hybrid Block3 softmax",
    "step4": "HE Block4",
    "step6": "HE Block5",
    "step7": "MPC GeLU mux",
}


def fnum(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def fmt(x, n=3):
    if x is None or not math.isfinite(float(x)):
        return ""
    return f"{float(x):.{n}f}"


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def read_values(path: Path):
    vals = []
    if not path.exists():
        return vals
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                vals.append(float(line))
            except ValueError:
                continue
    return vals


def write_csv(path: Path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def speedup(old, new):
    old = fnum(old, float("nan"))
    new = fnum(new, float("nan"))
    if not math.isfinite(old) or not math.isfinite(new) or new == 0:
        return float("nan")
    return old / new


def reduction(old, new):
    old = fnum(old, float("nan"))
    new = fnum(new, float("nan"))
    if not math.isfinite(old) or old == 0 or not math.isfinite(new):
        return float("nan")
    return (old - new) / old


def classify_phase(phase: str) -> str:
    if "offline_reusable" in phase or phase.startswith("alice_stream_preprocess_pp"):
        return "offline_reusable"
    if "mpc_to_ckks" in phase or "ckks_to_mpc" in phase:
        return "conversion_protocol"
    if any(k in phase for k in ["send", "recv", "reconstruct", "prepare_zero", "pack_"]):
        return "conversion_io_pack"
    he_tokens = [
        "he_",
        "linear1_qkv_and_qk",
        "ln2_he_chain",
        "softmax_v",
        "wo_ctpt",
        "residual_and_ln",
        "ffn1_core",
        "gelu_poly",
        "ffn2_ctpt",
        "ffn2_residual_add",
        "next_layer_block1_ln_part1",
    ]
    if any(k in phase for k in he_tokens):
        return "he_core_logged"
    if phase.startswith("mpc_") or "cmp" in phase or "mux" in phase or "reciprocal" in phase or "sum_exp" in phase:
        return "mpc_local"
    return "other_online"


def tag_to_block(tag: str) -> str:
    if tag == "STEP2":
        return "Block2"
    if tag.startswith("BLOCK"):
        return "Block" + tag[-1]
    return tag


def parse_timers(alice_log: Path):
    text = alice_log.read_text(errors="ignore") if alice_log.exists() else ""
    rows = []
    timer_re = re.compile(
        r"^\[BLB (STEP2|BLOCK[1345]) TIMER\] party=(\d+)"
        r"(?: layer=(\d+))? phase=([^ ]+) seconds=([0-9.eE+-]+)"
        r"(?: total=([0-9.eE+-]+))?"
        r"(?: comm_bytes=([0-9]+) rounds=([0-9]+))?",
        re.M,
    )
    offline_re = re.compile(
        r"^\[BLB (BLOCK[45]) OFFLINE\] phase=([^ ]+) seconds=([0-9.eE+-]+)",
        re.M,
    )
    for m in timer_re.finditer(text):
        tag, party, layer, phase, sec, total, comm, rounds = m.groups()
        rows.append(
            {
                "block": tag_to_block(tag),
                "phase": phase,
                "category": classify_phase(phase),
                "seconds": fnum(sec),
                "comm_bytes": int(comm or 0),
                "rounds": int(rounds or 0),
                "source": "timer",
            }
        )
    for m in offline_re.finditer(text):
        tag, phase, sec = m.groups()
        if tag == "BLOCK5" and phase == "ln_gamma_beta_plain_encode_offline_reusable":
            # Duplicated by alice_ln_plain_encode_offline_reusable TIMER.
            continue
        rows.append(
            {
                "block": tag_to_block(tag),
                "phase": phase,
                "category": "offline_reusable",
                "seconds": fnum(sec),
                "comm_bytes": 0,
                "rounds": 0,
                "source": "offline_marker",
            }
        )
    return rows


def parse_end_comm(alice_log: Path):
    text = alice_log.read_text(errors="ignore") if alice_log.exists() else ""
    matches = re.findall(r"> post-loop n_comm=([0-9.eE+-]+) n_rounds=([0-9.eE+-]+)", text)
    if not matches:
        matches = re.findall(r"> end-to-end n_comm=([0-9.eE+-]+) n_rounds=([0-9.eE+-]+)", text)
    if not matches:
        return 0.0, 0.0
    return fnum(matches[-1][0]), fnum(matches[-1][1])


def load_variant(root: Path, variant: str):
    base = root / variant
    by_step = {r["step"]: r for r in read_csv(base / "compare" / "step_error_by_step_propagated.csv")}
    timing = {r["step"]: r for r in read_csv(base / "compare" / "step_timing_summary.csv")}
    ops = {r["step"]: r for r in read_csv(base / "compare" / "operation_counts_by_step.csv")}
    timers = parse_timers(base / "run" / "alice.log")
    cat = defaultdict(float)
    comm = defaultdict(int)
    rounds = defaultdict(int)
    phase_rows = []
    for row in timers:
        b = row["block"]
        c = row["category"]
        cat[(b, c)] += row["seconds"]
        if c.startswith("conversion"):
            comm[b] += row["comm_bytes"]
            rounds[b] += row["rounds"]
        phase_rows.append({**row, "variant": variant})
    total_comm, total_rounds = parse_end_comm(base / "run" / "alice.log")
    return {
        "base": base,
        "by_step": by_step,
        "timing": timing,
        "ops": ops,
        "cat": cat,
        "comm": comm,
        "rounds": rounds,
        "phase_rows": phase_rows,
        "total_comm": total_comm,
        "total_rounds": total_rounds,
    }


def boundary_pass_rates(root: Path, variant: str):
    base = root / variant
    plain = root / "plain_trace"
    rows = []
    for block, names in BOUNDARY_FILES.items():
        count = 0
        sums = {thr: 0 for thr in PASS_THRESHOLDS}
        abs_sum = 0.0
        max_abs = 0.0
        for name in names:
            secure_vals = read_values(base / "secure_dump" / name)
            plain_vals = read_values(plain / name)
            n = min(len(secure_vals), len(plain_vals))
            if n == 0:
                continue
            for a, b in zip(secure_vals[:n], plain_vals[:n]):
                err = abs(a - b)
                abs_sum += err
                if err > max_abs:
                    max_abs = err
                for thr in PASS_THRESHOLDS:
                    if err <= thr:
                        sums[thr] += 1
            count += n
        row = {
            "variant": variant,
            "block_or_boundary": block,
            "count": count,
            "mean_abs": abs_sum / count if count else "",
            "max_abs": max_abs if count else "",
        }
        for thr in PASS_THRESHOLDS:
            row[f"pass_abs_le_{thr:g}"] = sums[thr] / count if count else ""
        rows.append(row)
    return rows


def raw_time(data, step_expr):
    if "+" in step_expr:
        return sum(raw_time(data, s) for s in step_expr.split("+"))
    row = data["timing"].get(step_expr, {})
    return fnum(row.get("total_time_s") or row.get("avg_time_s"))


def make_svg(path: Path, title: str, labels, legacy_vals, opt_vals, ylabel: str):
    width = 980
    height = 420
    left = 80
    bottom = 60
    top = 50
    plot_h = height - top - bottom
    plot_w = width - left - 30
    max_v = max([0.0] + [float(v) for v in legacy_vals + opt_vals])
    if max_v <= 0:
        max_v = 1.0
    group_w = plot_w / max(1, len(labels))
    bar_w = group_w * 0.28
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='{left}' y='28' font-size='20' font-weight='700'>{title}</text>",
        f"<text x='{left}' y='{height-15}' font-size='12'>{ylabel}</text>",
        f"<line x1='{left}' y1='{top+plot_h}' x2='{left+plot_w}' y2='{top+plot_h}' stroke='#333'/>",
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top+plot_h}' stroke='#333'/>",
        f"<rect x='{left+plot_w-190}' y='16' width='14' height='14' fill='#777'/>",
        f"<text x='{left+plot_w-170}' y='28' font-size='12'>legacy</text>",
        f"<rect x='{left+plot_w-105}' y='16' width='14' height='14' fill='#2b78d0'/>",
        f"<text x='{left+plot_w-85}' y='28' font-size='12'>optimized</text>",
    ]
    for i, label in enumerate(labels):
        cx = left + i * group_w + group_w * 0.5
        for j, (val, color) in enumerate([(legacy_vals[i], "#777"), (opt_vals[i], "#2b78d0")]):
            h = plot_h * float(val) / max_v
            x = cx + (j - 1) * bar_w
            y = top + plot_h - h
            parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w:.1f}' height='{h:.1f}' fill='{color}'/>")
            parts.append(f"<text x='{x+bar_w/2:.1f}' y='{y-4:.1f}' font-size='10' text-anchor='middle'>{float(val):.1f}</text>")
        parts.append(f"<text x='{cx:.1f}' y='{top+plot_h+22}' font-size='12' text-anchor='middle'>{label}</text>")
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--sample-id", type=int, required=True)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()

    data = {variant: load_variant(root, variant) for variant in VARIANTS}
    pass_rate_rows = []
    for variant in VARIANTS:
        pass_rate_rows.extend(boundary_pass_rates(root, variant))

    correctness_rows = []
    for block, step in STEP_TO_BLOCK.items():
        for variant in VARIANTS:
            row = data[variant]["by_step"].get(block, {})
            correctness_rows.append(
                {
                    "variant": variant,
                    "block_or_boundary": step,
                    "step": block,
                    "domain": STEP_DOMAIN.get(block, row.get("compute_domain", "")),
                    "count": row.get("count", ""),
                    "max_abs": row.get("max_abs", ""),
                    "mean_abs": row.get("mean_abs_weighted", ""),
                    "rmse": row.get("rmse_weighted", ""),
                    "worst_name": row.get("worst_name", ""),
                }
            )

    correctness_compare = []
    for block, label in STEP_TO_BLOCK.items():
        l = data["legacy"]["by_step"].get(block, {})
        o = data["optimized"]["by_step"].get(block, {})
        correctness_compare.append(
            {
                "block_or_boundary": label,
                "step": block,
                "legacy_max_abs": l.get("max_abs", ""),
                "optimized_max_abs": o.get("max_abs", ""),
                "legacy_rmse": l.get("rmse_weighted", ""),
                "optimized_rmse": o.get("rmse_weighted", ""),
                "legacy_mean_abs": l.get("mean_abs_weighted", ""),
                "optimized_mean_abs": o.get("mean_abs_weighted", ""),
                "rmse_delta_opt_minus_legacy": fnum(o.get("rmse_weighted"), float("nan")) - fnum(l.get("rmse_weighted"), float("nan")),
                "max_abs_delta_opt_minus_legacy": fnum(o.get("max_abs"), float("nan")) - fnum(l.get("max_abs"), float("nan")),
            }
        )

    perf_rows = []
    for block, step_expr in PERF_STEPS.items():
        timer_block = block
        if block == "Block5_HE_poly" or block == "Block5_total_to_output":
            timer_block = "Block5"
        row = {"block": block, "step": step_expr}
        for variant in VARIANTS:
            d = data[variant]
            raw = raw_time(d, step_expr)
            offline = d["cat"].get((timer_block, "offline_reusable"), 0.0)
            he_core = d["cat"].get((timer_block, "he_core_logged"), 0.0)
            conv = d["cat"].get((timer_block, "conversion_protocol"), 0.0)
            io_pack = d["cat"].get((timer_block, "conversion_io_pack"), 0.0)
            mpc = d["cat"].get((timer_block, "mpc_local"), 0.0)
            online = max(0.0, raw - offline)
            row.update(
                {
                    f"{variant}_raw_s": raw,
                    f"{variant}_offline_reusable_s": offline,
                    f"{variant}_online_s": online,
                    f"{variant}_he_core_logged_s": he_core,
                    f"{variant}_conversion_s": conv,
                    f"{variant}_io_pack_s": io_pack,
                    f"{variant}_mpc_local_s": mpc,
                    f"{variant}_conversion_comm_bytes": d["comm"].get(timer_block, 0),
                    f"{variant}_conversion_rounds": d["rounds"].get(timer_block, 0),
                }
            )
        row["raw_speedup"] = speedup(row["legacy_raw_s"], row["optimized_raw_s"])
        row["online_speedup"] = speedup(row["legacy_online_s"], row["optimized_online_s"])
        row["he_core_speedup"] = speedup(row["legacy_he_core_logged_s"], row["optimized_he_core_logged_s"])
        row["online_reduction"] = reduction(row["legacy_online_s"], row["optimized_online_s"])
        perf_rows.append(row)

    op_rows = []
    for block, step_expr in PERF_STEPS.items():
        if "+" in step_expr:
            continue
        row = {"block": block, "step": step_expr}
        for variant in VARIANTS:
            op = data[variant]["ops"].get(step_expr, {})
            for k in [
                "num_rot",
                "num_ct_pt",
                "num_ct_ct",
                "num_cmul_rescale_chain",
                "num_coeff_masks_no_rescale",
                "num_rescale",
            ]:
                row[f"{variant}_{k}"] = op.get(k, "")
        op_rows.append(row)

    phase_rows = []
    for variant in VARIANTS:
        phase_rows.extend(data[variant]["phase_rows"])

    report_dir = root / "combined_report"
    report_dir.mkdir(exist_ok=True)
    write_csv(
        report_dir / "correctness_by_variant.csv",
        correctness_rows,
        ["variant", "block_or_boundary", "step", "domain", "count", "max_abs", "mean_abs", "rmse", "worst_name"],
    )
    write_csv(
        report_dir / "correctness_compare.csv",
        correctness_compare,
        [
            "block_or_boundary",
            "step",
            "legacy_max_abs",
            "optimized_max_abs",
            "legacy_rmse",
            "optimized_rmse",
            "legacy_mean_abs",
            "optimized_mean_abs",
            "rmse_delta_opt_minus_legacy",
            "max_abs_delta_opt_minus_legacy",
        ],
    )
    write_csv(
        report_dir / "correctness_pass_rates.csv",
        pass_rate_rows,
        [
            "variant",
            "block_or_boundary",
            "count",
            "mean_abs",
            "max_abs",
            "pass_abs_le_1",
            "pass_abs_le_5",
            "pass_abs_le_10",
        ],
    )
    write_csv(
        report_dir / "performance_compare.csv",
        perf_rows,
        [
            "block",
            "step",
            "legacy_raw_s",
            "optimized_raw_s",
            "raw_speedup",
            "legacy_offline_reusable_s",
            "optimized_offline_reusable_s",
            "legacy_online_s",
            "optimized_online_s",
            "online_speedup",
            "online_reduction",
            "legacy_he_core_logged_s",
            "optimized_he_core_logged_s",
            "he_core_speedup",
            "legacy_conversion_s",
            "optimized_conversion_s",
            "legacy_conversion_comm_bytes",
            "optimized_conversion_comm_bytes",
            "legacy_conversion_rounds",
            "optimized_conversion_rounds",
        ],
    )
    write_csv(
        report_dir / "operation_counts_compare.csv",
        op_rows,
        [
            "block",
            "step",
            "legacy_num_rot",
            "optimized_num_rot",
            "legacy_num_ct_pt",
            "optimized_num_ct_pt",
            "legacy_num_ct_ct",
            "optimized_num_ct_ct",
            "legacy_num_cmul_rescale_chain",
            "optimized_num_cmul_rescale_chain",
            "legacy_num_coeff_masks_no_rescale",
            "optimized_num_coeff_masks_no_rescale",
            "legacy_num_rescale",
            "optimized_num_rescale",
        ],
    )
    write_csv(
        report_dir / "phase_events.csv",
        phase_rows,
        ["variant", "block", "phase", "category", "seconds", "comm_bytes", "rounds", "source"],
    )

    labels = [r["block"] for r in perf_rows]
    make_svg(
        report_dir / "online_by_block.svg",
        "Online Time by HE Block",
        labels,
        [r["legacy_online_s"] for r in perf_rows],
        [r["optimized_online_s"] for r in perf_rows],
        "seconds, lower is better",
    )
    make_svg(
        report_dir / "he_core_by_block.svg",
        "Logged HE Core Time by HE Block",
        labels,
        [r["legacy_he_core_logged_s"] for r in perf_rows],
        [r["optimized_he_core_logged_s"] for r in perf_rows],
        "seconds, lower is better",
    )

    md = []
    md.append("# Block1-5 HE Optimization Correctness and Performance Report")
    md.append("")
    md.append(f"Sample id: `{args.sample_id}`. One-layer secure run (`BLB_CKKS_NUM_LAYERS=1`, `BLB_SKIP_HEAD=1`) with real weights and input.")
    md.append("Plaintext is generated after the secure runs only for diagnostics; it is not used inside either secure execution.")
    md.append("")
    md.append("## Variants")
    md.append("")
    md.append("| variant | HE optimization flags |")
    md.append("|---|---|")
    md.append("| legacy | `BLB_OPT_HE12=0`, `BLB_BLOCK2_STRICT_GRAPH=0`, `BLB_SOFTMAX_OPT_SCALE_PLAN=0`, `BLB_BLOCK4_STRICT_GRAPH=0`, `BLB_OPT_HE_BLOCK5=0`, `BLB_BLOCK5_STRICT_GRAPH=0` |")
    md.append("| optimized | all above flags set to `1`; IKNP backend unchanged |")
    md.append("")
    md.append("## Correctness: Propagated Boundary Error")
    md.append("")
    md.append(
        "This table is propagated one-layer error against the plaintext trace. "
        "It does not substitute plaintext into the secure path, so later blocks include error amplified from earlier secure outputs."
    )
    md.append("")
    md.append("| block/boundary | legacy max | opt max | legacy rmse | opt rmse | delta rmse |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for r in correctness_compare:
        md.append(
            f"| {r['block_or_boundary']} ({r['step']}) | "
            f"{fmt(fnum(r['legacy_max_abs'], float('nan')), 6)} | "
            f"{fmt(fnum(r['optimized_max_abs'], float('nan')), 6)} | "
            f"{fmt(fnum(r['legacy_rmse'], float('nan')), 6)} | "
            f"{fmt(fnum(r['optimized_rmse'], float('nan')), 6)} | "
            f"{fmt(r['rmse_delta_opt_minus_legacy'], 6)} |"
        )
    md.append("")
    md.append("## Correctness Rate by Absolute-Error Threshold")
    md.append("")
    md.append("| block/boundary | legacy <=1 | opt <=1 | legacy <=5 | opt <=5 | legacy <=10 | opt <=10 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    pass_by = {(r["variant"], r["block_or_boundary"]): r for r in pass_rate_rows}
    for block in BOUNDARY_FILES:
        l = pass_by.get(("legacy", block), {})
        o = pass_by.get(("optimized", block), {})
        md.append(
            f"| {block} | "
            f"{fmt(fnum(l.get('pass_abs_le_1'), float('nan')) * 100, 2)}% | "
            f"{fmt(fnum(o.get('pass_abs_le_1'), float('nan')) * 100, 2)}% | "
            f"{fmt(fnum(l.get('pass_abs_le_5'), float('nan')) * 100, 2)}% | "
            f"{fmt(fnum(o.get('pass_abs_le_5'), float('nan')) * 100, 2)}% | "
            f"{fmt(fnum(l.get('pass_abs_le_10'), float('nan')) * 100, 2)}% | "
            f"{fmt(fnum(o.get('pass_abs_le_10'), float('nan')) * 100, 2)}% |"
        )
    md.append("")
    md.append(
        "For this new sample, Block5 and the following Block1 show large propagated error. "
        "That is a correctness warning for this diagnostic input, not a reporting artifact."
    )
    md.append("")
    md.append("## Performance: Raw / Online / HE Core")
    md.append("")
    md.append("| block | legacy raw | opt raw | raw speedup | legacy online | opt online | online speedup | legacy HE core | opt HE core | HE speedup |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in perf_rows:
        md.append(
            f"| {r['block']} | {fmt(r['legacy_raw_s'], 3)} | {fmt(r['optimized_raw_s'], 3)} | "
            f"{fmt(r['raw_speedup'], 3)}x | {fmt(r['legacy_online_s'], 3)} | "
            f"{fmt(r['optimized_online_s'], 3)} | {fmt(r['online_speedup'], 3)}x | "
            f"{fmt(r['legacy_he_core_logged_s'], 3)} | {fmt(r['optimized_he_core_logged_s'], 3)} | "
            f"{fmt(r['he_core_speedup'], 3)}x |"
        )
    md.append("")
    md.append("## HE Heavyweight Operation Counts")
    md.append("")
    md.append("| block | rot legacy/opt | ct-pt legacy/opt | ct-ct legacy/opt | cmul+rescale legacy/opt | rescale legacy/opt |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for r in op_rows:
        md.append(
            f"| {r['block']} | {r.get('legacy_num_rot','')}/{r.get('optimized_num_rot','')} | "
            f"{r.get('legacy_num_ct_pt','')}/{r.get('optimized_num_ct_pt','')} | "
            f"{r.get('legacy_num_ct_ct','')}/{r.get('optimized_num_ct_ct','')} | "
            f"{r.get('legacy_num_cmul_rescale_chain','')}/{r.get('optimized_num_cmul_rescale_chain','')} | "
            f"{r.get('legacy_num_rescale','')}/{r.get('optimized_num_rescale','')} |"
        )
    md.append("")
    md.append("## Run Communication")
    md.append("")
    md.append("| variant | n_comm GiB | rounds |")
    md.append("|---|---:|---:|")
    for variant in VARIANTS:
        comm = data[variant]["total_comm"]
        md.append(f"| {variant} | {fmt(comm / (1024**3), 3)} | {fmt(data[variant]['total_rounds'], 0)} |")
    md.append("")
    md.append("## Generated Data")
    for name in [
        "correctness_by_variant.csv",
        "correctness_compare.csv",
        "performance_compare.csv",
        "correctness_pass_rates.csv",
        "operation_counts_compare.csv",
        "phase_events.csv",
        "online_by_block.svg",
        "he_core_by_block.svg",
    ]:
        md.append(f"- `combined_report/{name}`")
    md.append("- Per-variant raw reports: `legacy/compare/report.md`, `optimized/compare/report.md`")
    (report_dir / "report.md").write_text("\n".join(md) + "\n")

    print(json.dumps({"report": str(report_dir / "report.md")}, indent=2))


if __name__ == "__main__":
    main()
