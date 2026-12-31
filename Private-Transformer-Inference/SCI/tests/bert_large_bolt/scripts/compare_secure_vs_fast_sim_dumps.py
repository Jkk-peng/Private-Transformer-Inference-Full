#!/usr/bin/env python3
"""Compare secure debug dumps against fast-sim debug dumps.

This is intentionally independent from the plaintext-reference compare script:
the question here is whether the semisecure fast simulation reproduces the
fully secure MPC/conversion/head path for the same HE variant and input id.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np


def load_values(path: Path) -> np.ndarray:
    vals: list[float] = []
    with path.open(errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line.split()[0]))
    return np.asarray(vals, dtype=np.float64)


def stage_key(name: str) -> tuple[int, int, str]:
    if name == "final_logits_alice.txt":
        return (999, 999, name)
    m = re.match(r"L(\d+)_step(\d+)_OUT_", name)
    if m:
        return (int(m.group(1)), int(m.group(2)), name)
    m = re.match(r"head_step(\d+)_OUT_", name)
    if m:
        return (998, int(m.group(1)), name)
    m = re.match(r"L(\d+)_", name)
    if m:
        return (int(m.group(1)), 500, name)
    return (997, 997, name)


def stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    n = min(a.size, b.size)
    if n == 0:
        return {
            "count": 0,
            "rmse": math.nan,
            "max_abs": math.nan,
            "mean_abs": math.nan,
            "p95_abs": math.nan,
            "corr": math.nan,
            "first_bad_idx": -1,
            "secure_at_first_bad": math.nan,
            "fast_at_first_bad": math.nan,
        }
    a = a[:n]
    b = b[:n]
    d = a - b
    ad = np.abs(d)
    max_abs = float(np.max(ad))
    first_bad = int(np.argmax(ad > 1e-6)) if np.any(ad > 1e-6) else -1
    if n > 1 and float(np.std(a)) > 0.0 and float(np.std(b)) > 0.0:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = math.nan
    return {
        "count": n,
        "rmse": math.sqrt(float(np.mean(d * d))),
        "max_abs": max_abs,
        "mean_abs": float(np.mean(ad)),
        "p95_abs": float(np.percentile(ad, 95)),
        "corr": corr,
        "first_bad_idx": first_bad,
        "secure_at_first_bad": float(a[first_bad]) if first_bad >= 0 else math.nan,
        "fast_at_first_bad": float(b[first_bad]) if first_bad >= 0 else math.nan,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secure-dump", required=True, type=Path)
    ap.add_argument("--fast-dump", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    secure_files = {p.name: p for p in args.secure_dump.glob("*.txt")}
    fast_files = {p.name: p for p in args.fast_dump.glob("*.txt")}
    common = sorted(set(secure_files) & set(fast_files), key=stage_key)

    rows: list[dict[str, object]] = []
    for name in common:
        s = load_values(secure_files[name])
        f = load_values(fast_files[name])
        row = {"name": name, **stats(s, f)}
        row["secure_size"] = int(s.size)
        row["fast_size"] = int(f.size)
        rows.append(row)

    csv_path = args.out_dir / "secure_vs_fast_sim_dump_compare.csv"
    fields = [
        "name",
        "secure_size",
        "fast_size",
        "count",
        "rmse",
        "max_abs",
        "mean_abs",
        "p95_abs",
        "corr",
        "first_bad_idx",
        "secure_at_first_bad",
        "fast_at_first_bad",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    by_stage = rows
    by_error = sorted(rows, key=lambda r: float(r["rmse"]), reverse=True)
    missing_secure = sorted(set(fast_files) - set(secure_files), key=stage_key)
    missing_fast = sorted(set(secure_files) - set(fast_files), key=stage_key)

    def fmt(v: object) -> str:
        try:
            x = float(v)
        except Exception:
            return str(v)
        if not math.isfinite(x):
            return "nan"
        return f"{x:.6g}"

    lines: list[str] = []
    lines.append("# Secure vs fast-sim dump compare")
    lines.append("")
    lines.append(f"- secure dump: `{args.secure_dump.resolve()}`")
    lines.append(f"- fast-sim dump: `{args.fast_dump.resolve()}`")
    lines.append(f"- common files: `{len(common)}`")
    lines.append(f"- missing in secure: `{len(missing_secure)}`")
    lines.append(f"- missing in fast-sim: `{len(missing_fast)}`")
    lines.append("")
    lines.append("## First Stages")
    lines.append("")
    lines.append("| name | rmse | max_abs | corr | first_bad_idx | secure | fast |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in by_stage[: args.top_k]:
        lines.append(
            f"| `{row['name']}` | {fmt(row['rmse'])} | {fmt(row['max_abs'])} | "
            f"{fmt(row['corr'])} | {row['first_bad_idx']} | "
            f"{fmt(row['secure_at_first_bad'])} | {fmt(row['fast_at_first_bad'])} |"
        )
    lines.append("")
    lines.append("## Worst RMSE")
    lines.append("")
    lines.append("| name | rmse | max_abs | corr | first_bad_idx | secure | fast |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in by_error[: args.top_k]:
        lines.append(
            f"| `{row['name']}` | {fmt(row['rmse'])} | {fmt(row['max_abs'])} | "
            f"{fmt(row['corr'])} | {row['first_bad_idx']} | "
            f"{fmt(row['secure_at_first_bad'])} | {fmt(row['fast_at_first_bad'])} |"
        )
    if missing_secure:
        lines.append("")
        lines.append("## Present only in fast-sim")
        lines.extend(f"- `{x}`" for x in missing_secure[: args.top_k])
    if missing_fast:
        lines.append("")
        lines.append("## Present only in secure")
        lines.extend(f"- `{x}`" for x in missing_fast[: args.top_k])

    report_path = args.out_dir / "secure_vs_fast_sim_dump_compare.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
