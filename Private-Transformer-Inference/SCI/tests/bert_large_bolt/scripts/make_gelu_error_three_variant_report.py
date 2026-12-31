#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from collections import defaultdict

VARIANTS = ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]
VARIANT_LABEL = {
    "legacy_deg4": "原始 BLB 图 + degree4",
    "heopt_deg4": "HE 图优化 + degree4",
    "heopt_layerwise": "HE 图优化 + 分层 degree",
}
KEY_LAYERS = [0, 5]
KEY_BOUNDARIES = [
    ("step6", "x_array", "FFN1 output / GeLU input"),
    ("step6", "gelu_poly_flat", "GELU positive polynomial"),
    ("step6", "gelu_poly_neg_flat", "GELU negative polynomial"),
    ("step7", "post_gelu", "MPC mux post-GELU"),
    ("step8", "ffn2", "FFN2 output + residual"),
    ("step8", "x_flat_avg", "next LN input x-mean"),
]
BLOCK_BOUNDARIES = [
    ("Block2", 0, "step2", "qkv_0", "QK/QKV boundary"),
    ("Block2", 0, "step2", "packed_V", "V boundary"),
    ("Block3", 0, "step3", "softmax_qk", "softmax output"),
    ("Block4", 0, "step4", "x_flat_avg", "attn+Wo+LN1 x-mean"),
    ("Block1", 0, "step8", "x_flat_avg", "FFN2+next LN x-mean"),
    ("Block2", 5, "step2", "qkv_0", "QK/QKV boundary"),
    ("Block2", 5, "step2", "packed_V", "V boundary"),
    ("Block3", 5, "step3", "softmax_qk", "softmax output"),
    ("Block4", 5, "step4", "x_flat_avg", "attn+Wo+LN1 x-mean"),
    ("Block1", 5, "step8", "x_flat_avg", "FFN2+next LN x-mean"),
]


def read_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fnum(row: dict, key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except Exception:
        return float("nan")


def fmt(x: float, digits: int = 4) -> str:
    if x is None or not math.isfinite(x):
        return "nan"
    if abs(x) >= 1000:
        return f"{x:.2f}"
    if abs(x) >= 10:
        return f"{x:.3f}"
    return f"{x:.{digits}f}"


def pct_delta(a: float, b: float) -> str:
    if not math.isfinite(a) or not math.isfinite(b) or a == 0:
        return "nan"
    return f"{(b - a) / a * 100.0:+.2f}%"


def match_row(rows: list[dict], layer: int, step: str, token: str) -> dict | None:
    candidates = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        try:
            if int(r.get("layer", -99)) != layer:
                continue
        except Exception:
            continue
        if r.get("step") != step:
            continue
        name = r.get("name", "")
        if token in name:
            candidates.append(r)
    if not candidates:
        return None
    return max(candidates, key=lambda r: int(float(r.get("count", 0) or 0)))


def load_variant_rows(run_root: pathlib.Path) -> dict[str, list[dict]]:
    return {
        v: read_csv(run_root / v / "compare" / "step_error_stats.csv")
        for v in VARIANTS
    }


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summarize_key_points(run_root: pathlib.Path, rows_by_variant: dict[str, list[dict]]) -> list[dict]:
    out = []
    for layer in KEY_LAYERS:
        for step, token, label in KEY_BOUNDARIES:
            entry = {"layer": layer, "boundary": label, "step": step, "token": token}
            for v in VARIANTS:
                r = match_row(rows_by_variant[v], layer, step, token)
                if r is None:
                    entry[f"{v}_status"] = "missing"
                    continue
                entry[f"{v}_max_abs"] = fnum(r, "max_abs")
                entry[f"{v}_mean_abs"] = fnum(r, "mean_abs")
                entry[f"{v}_rmse"] = fnum(r, "rmse")
                entry[f"{v}_p95_abs"] = fnum(r, "p95_abs")
                entry[f"{v}_corr"] = fnum(r, "corr")
                entry[f"{v}_plain_mean_abs"] = fnum(r, "plain_mean_abs")
                entry[f"{v}_rel_rmse"] = fnum(r, "rel_rmse_to_plain_rms")
            if "legacy_deg4_rmse" in entry and "heopt_deg4_rmse" in entry:
                entry["he_graph_delta_rmse_pct"] = pct_delta(entry["legacy_deg4_rmse"], entry["heopt_deg4_rmse"])
            if "heopt_deg4_rmse" in entry and "heopt_layerwise_rmse" in entry:
                entry["degree_delta_rmse_pct"] = pct_delta(entry["heopt_deg4_rmse"], entry["heopt_layerwise_rmse"])
            out.append(entry)
    return out


def summarize_block_points(rows_by_variant: dict[str, list[dict]]) -> list[dict]:
    out = []
    for block, layer, step, token, label in BLOCK_BOUNDARIES:
        legacy = match_row(rows_by_variant["legacy_deg4"], layer, step, token)
        opt = match_row(rows_by_variant["heopt_deg4"], layer, step, token)
        deg = match_row(rows_by_variant["heopt_layerwise"], layer, step, token)
        row = {"block": block, "layer": layer, "boundary": label, "step": step, "token": token}
        for v, r in [("legacy_deg4", legacy), ("heopt_deg4", opt), ("heopt_layerwise", deg)]:
            if r is None:
                row[f"{v}_status"] = "missing"
            else:
                row[f"{v}_rmse"] = fnum(r, "rmse")
                row[f"{v}_mean_abs"] = fnum(r, "mean_abs")
                row[f"{v}_max_abs"] = fnum(r, "max_abs")
                row[f"{v}_rel_rmse"] = fnum(r, "rel_rmse_to_plain_rms")
        if legacy and opt:
            row["he_graph_delta_rmse_pct"] = pct_delta(row["legacy_deg4_rmse"], row["heopt_deg4_rmse"])
        if opt and deg:
            row["degree_delta_rmse_pct"] = pct_delta(row["heopt_deg4_rmse"], row["heopt_layerwise_rmse"])
        out.append(row)
    return out


def load_outliers(run_root: pathlib.Path) -> list[dict]:
    path = run_root / "plain_layerwise" / "plain_trace_summary.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return data.get("gelu_outliers", [])


def md_key_table(rows: list[dict]) -> list[str]:
    lines = [
        "| layer | boundary | legacy rmse/mean/max | HE-opt rmse/mean/max | HE-opt+degree rmse/mean/max | HE graph ΔRMSE | degree ΔRMSE |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        def triple(v: str) -> str:
            if f"{v}_rmse" not in r:
                return "missing"
            return f"{fmt(r[f'{v}_rmse'])}/{fmt(r[f'{v}_mean_abs'])}/{fmt(r[f'{v}_max_abs'])}"
        lines.append(
            f"| {r['layer']} | {r['boundary']} | {triple('legacy_deg4')} | "
            f"{triple('heopt_deg4')} | {triple('heopt_layerwise')} | "
            f"{r.get('he_graph_delta_rmse_pct', 'nan')} | {r.get('degree_delta_rmse_pct', 'nan')} |"
        )
    return lines


def md_block_table(rows: list[dict]) -> list[str]:
    lines = [
        "| block | layer | boundary | legacy RMSE | HE-opt RMSE | HE graph Δ | HE-opt+degree RMSE | degree Δ |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['block']} | {r['layer']} | {r['boundary']} | "
            f"{fmt(r.get('legacy_deg4_rmse', float('nan')))} | "
            f"{fmt(r.get('heopt_deg4_rmse', float('nan')))} | "
            f"{r.get('he_graph_delta_rmse_pct', 'nan')} | "
            f"{fmt(r.get('heopt_layerwise_rmse', float('nan')))} | "
            f"{r.get('degree_delta_rmse_pct', 'nan')} |"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--sample-id", type=int, required=True)
    ap.add_argument("--layers", type=int, default=6)
    args = ap.parse_args()

    run_root = pathlib.Path(args.run_root).resolve()
    out_dir = run_root / "gelu_error_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_variant = load_variant_rows(run_root)
    key_rows = summarize_key_points(run_root, rows_by_variant)
    block_rows = summarize_block_points(rows_by_variant)
    outliers = load_outliers(run_root)

    write_csv(out_dir / "key_layer0_layer5_boundaries.csv", key_rows)
    write_csv(out_dir / "block_boundary_legacy_heopt_degree.csv", block_rows)
    write_csv(out_dir / "layerwise_gelu_outliers.csv", outliers)

    md = []
    md.append("# GELU 梯度近似误差分解报告\n")
    md.append(f"- sample id: `{args.sample_id}`")
    md.append(f"- secure layers: `0..{args.layers - 1}`")
    md.append(f"- run root: `{run_root}`")
    md.append("")
    md.append("## 三类实验")
    md.append("| variant | 含义 | plaintext 对照 |")
    md.append("| --- | --- | --- |")
    md.append("| legacy_deg4 | 原始 BLB HE 图，不开启 HE 图优化，强制 GeLU degree4 | plain_deg4 |")
    md.append("| heopt_deg4 | 开启 Block1/2/3/4/5 HE 图优化，强制 GeLU degree4 | plain_deg4 |")
    md.append("| heopt_layerwise | 开启 HE 图优化，并使用 MRPC 分层 GeLU schedule | plain_layerwise |")
    md.append("")
    md.append("注意：plaintext trace 仍是诊断用 fixed/NumPy 近似，不是 CKKS/MPC bit-exact trace；本报告主要用于比较三类 secure 方案之间的误差趋势。")
    md.append("")
    md.append("## Layer0 / Layer5 关键边界")
    md.extend(md_key_table(key_rows))
    md.append("")
    md.append("解释：`rmse/mean/max` 分别是相对对应 plaintext trace 的 RMSE、mean_abs、max_abs。")
    md.append("")
    md.append("## 前四个 HE Block 的图优化影响")
    md.extend(md_block_table(block_rows))
    md.append("")
    if outliers:
        md.append("## Layerwise GeLU Outlier")
        md.append("| layer | degree | >2.7 | <-2.7 | min | max | mean_abs | max_abs |")
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in outliers[:args.layers]:
            md.append(
                f"| {r.get('layer')} | {r.get('degree')} | {r.get('gt_2p7')} | {r.get('lt_neg_2p7')} | "
                f"{fmt(float(r.get('min', float('nan'))))} | {fmt(float(r.get('max', float('nan'))))} | "
                f"{fmt(float(r.get('mean_abs', float('nan'))))} | {fmt(float(r.get('max_abs', float('nan'))))} |"
            )
        md.append("")
    md.append("## 初步结论")
    md.append("1. `legacy_deg4 -> heopt_deg4` 反映纯 HE 图优化是否引入额外数值误差；若 delta 接近 0 或下降，说明优化主要是 scale/rescale 图等价变换。")
    md.append("2. `heopt_deg4 -> heopt_layerwise` 在 layer0 主要反映 degree1 低阶近似的影响；在 layer5 schedule 仍是 degree4，若差异很小，可以把实现/scale 误差与低阶近似误差分开。")
    md.append("3. outlier 外当前 GeLU 走 `max(x,0)`：`x<=-2.7` 输出 0，`x>=2.7` 输出 x。若 layerwise 误差在 post_gelu 后明显增加，优先看该层 outlier 与 degree1 近 0 系统偏差。")
    md.append("")
    md.append("## 数据文件")
    md.append("- `key_layer0_layer5_boundaries.csv`")
    md.append("- `block_boundary_legacy_heopt_degree.csv`")
    md.append("- `layerwise_gelu_outliers.csv`")

    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    print(out_dir / "report.md")


if __name__ == "__main__":
    main()
