#!/usr/bin/env python3
"""Build a compact secure-vs-fast-simulation correctness report."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_logits(path: Path) -> List[float]:
    vals: List[float] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        vals.append(float(line.split()[0]))
    return vals


def find_logits(root: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for path in root.rglob("final_logits_alice.txt"):
        rel = path.relative_to(root)
        variant = rel.parts[0] if rel.parts else path.parent.name
        if variant in {"secure_dump", "run", "compare"} and len(rel.parts) > 1:
            variant = rel.parts[-3]
        out[variant] = path
    return out


def rmse_max(a: List[float], b: List[float]) -> Tuple[float, float]:
    n = min(len(a), len(b))
    if n == 0:
        return float("nan"), float("nan")
    diffs = [a[i] - b[i] for i in range(n)]
    return math.sqrt(sum(d * d for d in diffs) / n), max(abs(d) for d in diffs)


def parse_float(row: dict, names: Iterable[str]) -> float | None:
    for name in names:
        if name in row and row[name] not in {"", "nan", "NaN", None}:
            try:
                return float(row[name])
            except ValueError:
                pass
    return None


def summarize_compare(root: Path, limit: int = 8) -> Dict[str, List[dict]]:
    summary: Dict[str, List[dict]] = {}
    for csv_path in root.rglob("compare/*.csv"):
        rel = csv_path.relative_to(root)
        variant = rel.parts[0] if rel.parts else csv_path.parent.parent.name
        rows: List[dict] = []
        try:
            with csv_path.open(newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    corr = parse_float(row, ["corr", "correlation", "pearson"])
                    rmse = parse_float(row, ["rmse", "RMSE"])
                    max_abs = parse_float(row, ["max_abs", "max", "max_abs_diff"])
                    tag = (
                        row.get("tag")
                        or row.get("name")
                        or row.get("file")
                        or row.get("path")
                        or csv_path.name
                    )
                    if corr is None and rmse is None and max_abs is None:
                        continue
                    rows.append(
                        {
                            "tag": tag,
                            "corr": corr,
                            "rmse": rmse,
                            "max_abs": max_abs,
                            "csv": str(rel),
                        }
                    )
        except Exception:
            continue
        if not rows:
            continue
        rows.sort(
            key=lambda r: (
                1.0 if r["corr"] is None else r["corr"],
                -(0.0 if r["rmse"] is None else r["rmse"]),
                -(0.0 if r["max_abs"] is None else r["max_abs"]),
            )
        )
        summary.setdefault(variant, []).extend(rows[:limit])
    for variant in list(summary):
        summary[variant].sort(
            key=lambda r: (
                1.0 if r["corr"] is None else r["corr"],
                -(0.0 if r["rmse"] is None else r["rmse"]),
                -(0.0 if r["max_abs"] is None else r["max_abs"]),
            )
        )
        summary[variant] = summary[variant][:limit]
    return summary


def fmt_float(v: float | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NA"
    return f"{v:.6g}"


def main() -> int:
    if len(sys.argv) not in {3, 4}:
        print(
            "usage: make_fast_sim_effect_report.py SECURE_ROOT FAST_SIM_ROOT [OUT.md]",
            file=sys.stderr,
        )
        return 2
    secure_root = Path(sys.argv[1]).resolve()
    fast_root = Path(sys.argv[2]).resolve()
    secure_logits = find_logits(secure_root)
    fast_logits = find_logits(fast_root)
    variants = sorted(set(secure_logits) | set(fast_logits))

    lines: List[str] = []
    lines.append("# Fast correctness simulation report")
    lines.append("")
    lines.append(f"- secure root: `{secure_root}`")
    lines.append(f"- fast-sim root: `{fast_root}`")
    lines.append("- mode: HE graph unchanged by default; MPC/conversion/head simulated in plaintext fixed point")
    lines.append("- Block3 note: real CKKS HE exp is preserved; softmax MPC parts such as row max, sum, reciprocal, and division are plaintext fixed-point simulation by default")
    lines.append("- oracle note: plaintext softmax oracle is excluded unless `BLB_SOFTMAX_ORACLE=1` or `BLB_FAST_SIM_SOFTMAX_ORACLE=1` is set")
    lines.append("")
    lines.append("## Final logits")
    lines.append("")
    lines.append("| variant | secure logits | fast-sim logits | rmse | max_abs | pred match |")
    lines.append("| --- | --- | --- | ---: | ---: | --- |")
    for variant in variants:
        s_path = secure_logits.get(variant)
        f_path = fast_logits.get(variant)
        if not s_path or not f_path:
            lines.append(f"| {variant} | missing | missing | NA | NA | NA |")
            continue
        s_vals = load_logits(s_path)
        f_vals = load_logits(f_path)
        rmse, max_abs = rmse_max(s_vals, f_vals)
        pred_s = max(range(len(s_vals)), key=lambda i: s_vals[i]) if s_vals else -1
        pred_f = max(range(len(f_vals)), key=lambda i: f_vals[i]) if f_vals else -1
        lines.append(
            f"| {variant} | `{s_vals}` | `{f_vals}` | {rmse:.6g} | "
            f"{max_abs:.6g} | {'MATCH' if pred_s == pred_f else 'MISMATCH'} |"
        )

    for title, root in [("Secure local compare worst rows", secure_root),
                        ("Fast-sim local compare worst rows", fast_root)]:
        summary = summarize_compare(root)
        lines.append("")
        lines.append(f"## {title}")
        if not summary:
            lines.append("")
            lines.append("No compare CSV rows found.")
            continue
        for variant in sorted(summary):
            lines.append("")
            lines.append(f"### {variant}")
            lines.append("")
            lines.append("| tag | corr | rmse | max_abs | csv |")
            lines.append("| --- | ---: | ---: | ---: | --- |")
            for row in summary[variant]:
                lines.append(
                    f"| `{row['tag']}` | {fmt_float(row['corr'])} | "
                    f"{fmt_float(row['rmse'])} | {fmt_float(row['max_abs'])} | "
                    f"`{row['csv']}` |"
                )

    report = "\n".join(lines) + "\n"
    if len(sys.argv) == 4:
        Path(sys.argv[3]).write_text(report)
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
