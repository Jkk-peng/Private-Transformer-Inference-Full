#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


VARIANT_LABELS = {
    "legacy_deg4": "legacy",
    "heopt_deg4": "HE-opt degree4",
    "heopt_layerwise": "HE-opt layerwise",
}

LINE_RE = re.compile(
    r"^\[BLB MPC2CKKS FINE\] party=(\d+) call=(\d+) phase=([^ ]+) "
    r"seconds=([0-9.eE+-]+) total=([0-9.eE+-]+) payloads=([0-9]+) "
    r"slot=([0-9]+) items=([-0-9]+) bitwidth=([0-9]+) s_in=([0-9]+) "
    r"s_fft=([0-9]+) s_out=([0-9]+) ell=([-0-9]+) scale=([-0-9]+) "
    r"limbs=([0-9]+) half=([01])"
)


def fnum(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def fmt(x: float, n: int = 3) -> str:
    if x is None or not math.isfinite(float(x)):
        return "-"
    return f"{float(x):.{n}f}"


def pct(x: float, total: float) -> str:
    if not math.isfinite(x) or not math.isfinite(total) or total <= 0:
        return "-"
    return f"{x / total * 100.0:.1f}%"


def delta_pct(base: float, new: float) -> str:
    if not math.isfinite(base) or not math.isfinite(new) or base == 0:
        return "-"
    return f"{(new - base) / base * 100.0:+.1f}%"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_log(variant: str, path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(errors="ignore").splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        (
            party,
            call,
            phase,
            seconds,
            total,
            payloads,
            slot,
            items,
            bitwidth,
            s_in,
            s_fft,
            s_out,
            ell,
            scale,
            limbs,
            half,
        ) = m.groups()
        rows.append(
            {
                "variant": variant,
                "party": int(party),
                "call": int(call),
                "phase": phase,
                "seconds": fnum(seconds),
                "total": fnum(total),
                "payloads": int(payloads),
                "slot": int(slot),
                "items": int(items),
                "bitwidth": int(bitwidth),
                "s_in": int(s_in),
                "s_fft": int(s_fft),
                "s_out": int(s_out),
                "ell": int(ell),
                "scale": int(scale),
                "limbs": int(limbs),
                "half": int(half),
            }
        )
    return rows


def load_rows(run_root: Path, variants: list[str]) -> list[dict]:
    rows: list[dict] = []
    for variant in variants:
        run_dir = run_root / variant / "run"
        rows.extend(parse_log(variant, run_dir / "alice.log"))
        rows.extend(parse_log(variant, run_dir / "bob.log"))
    return rows


def aggregate(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    per_call_phase: dict[tuple, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    per_call_meta: dict[tuple, dict] = {}
    per_call_total: dict[tuple, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    per_call_desc: dict[tuple, dict] = {}

    for r in rows:
        phase_key = (r["variant"], r["call"], r["phase"])
        party = r["party"]
        per_call_phase[phase_key][party] += r["seconds"]
        per_call_meta[phase_key] = {
            "variant": r["variant"],
            "call": r["call"],
            "phase": r["phase"],
            "payloads": r["payloads"],
            "slot": r["slot"],
            "bitwidth": r["bitwidth"],
            "s_in": r["s_in"],
            "s_fft": r["s_fft"],
            "s_out": r["s_out"],
            "half": r["half"],
        }
        call_key = (r["variant"], r["call"])
        per_call_total[call_key][party] = max(per_call_total[call_key][party], r["total"])
        per_call_desc[call_key] = {
            "variant": r["variant"],
            "call": r["call"],
            "payloads": r["payloads"],
            "slot": r["slot"],
            "bitwidth": r["bitwidth"],
            "s_in": r["s_in"],
            "s_fft": r["s_fft"],
            "s_out": r["s_out"],
            "half": r["half"],
        }

    event_rows: list[dict] = []
    for key, party_s in sorted(per_call_phase.items()):
        a = party_s.get(1, 0.0)
        b = party_s.get(2, 0.0)
        mx = max(a, b)
        event_rows.append(
            {
                **per_call_meta[key],
                "alice_s": a,
                "bob_s": b,
                "maxparty_s": mx,
                "alice_wait_proxy_s": max(0.0, mx - a),
                "bob_wait_proxy_s": max(0.0, mx - b),
            }
        )

    phase_rows_by_key: dict[tuple, dict] = {}
    for r in event_rows:
        key = (r["variant"], r["phase"])
        if key not in phase_rows_by_key:
            phase_rows_by_key[key] = {
                "variant": r["variant"],
                "phase": r["phase"],
                "alice_s": 0.0,
                "bob_s": 0.0,
                "maxparty_s": 0.0,
                "alice_wait_proxy_s": 0.0,
                "bob_wait_proxy_s": 0.0,
                "calls": 0,
            }
        dst = phase_rows_by_key[key]
        for f in [
            "alice_s",
            "bob_s",
            "maxparty_s",
            "alice_wait_proxy_s",
            "bob_wait_proxy_s",
        ]:
            dst[f] += float(r[f])
        dst["calls"] += 1
    phase_rows = sorted(phase_rows_by_key.values(), key=lambda r: (r["variant"], r["phase"]))

    call_rows: list[dict] = []
    for key, party_t in sorted(per_call_total.items()):
        a = party_t.get(1, 0.0)
        b = party_t.get(2, 0.0)
        mx = max(a, b)
        call_rows.append(
            {
                **per_call_desc[key],
                "alice_total_s": a,
                "bob_total_s": b,
                "maxparty_total_s": mx,
                "alice_wait_proxy_s": max(0.0, mx - a),
                "bob_wait_proxy_s": max(0.0, mx - b),
            }
        )
    return event_rows, phase_rows, call_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--variants", nargs="*", default=["legacy_deg4", "heopt_deg4"])
    args = ap.parse_args()

    rows = load_rows(args.run_root, args.variants)
    if not rows:
        raise SystemExit(f"no [BLB MPC2CKKS FINE] rows found under {args.run_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_rows, phase_rows, call_rows = aggregate(rows)
    write_csv(args.out_dir / "mpc2ckks_fine_phase_call_events.csv", event_rows)
    write_csv(args.out_dir / "mpc2ckks_fine_phase_summary.csv", phase_rows)
    write_csv(args.out_dir / "mpc2ckks_fine_call_summary.csv", call_rows)

    totals = defaultdict(float)
    for r in phase_rows:
        totals[r["variant"]] += float(r["maxparty_s"])

    phase_order = [
        "slot_input_pack",
        "slot_fix_input",
        "slot_scale_align",
        "slot_unflatten",
        "local_ifft_encode",
        "flatten_ifft_coeffs",
        "crt_residue_alloc",
        "coeff_fix_input",
        "coeff_mask_reduce",
        "coeff_scale_align_extend",
        "exact_msb_wrap",
        "crt_limb_fill",
        "ckks_ntt_crt",
        "single_ring_to_field",
        "single_sign_correct",
        "single_encode_vector_build",
        "single_ckks_ntt",
    ]
    phase_index = {p: i for i, p in enumerate(phase_order)}
    sorted_phase_rows = sorted(
        phase_rows,
        key=lambda r: (
            r["variant"],
            phase_index.get(r["phase"], 999),
            r["phase"],
        ),
    )
    phase_md = [
        [
            VARIANT_LABELS.get(r["variant"], r["variant"]),
            r["phase"],
            str(r["calls"]),
            fmt(float(r["alice_s"])),
            fmt(float(r["bob_s"])),
            fmt(float(r["maxparty_s"])),
            pct(float(r["maxparty_s"]), totals[r["variant"]]),
            fmt(float(r["alice_wait_proxy_s"])),
            fmt(float(r["bob_wait_proxy_s"])),
        ]
        for r in sorted_phase_rows
    ]

    base_by_phase = {
        r["phase"]: float(r["maxparty_s"])
        for r in phase_rows
        if r["variant"] == "legacy_deg4"
    }
    compare_md = []
    for r in sorted_phase_rows:
        if r["variant"] == "legacy_deg4":
            continue
        base = base_by_phase.get(r["phase"], float("nan"))
        compare_md.append(
            [
                r["phase"],
                fmt(base),
                fmt(float(r["maxparty_s"])),
                delta_pct(base, float(r["maxparty_s"])),
            ]
        )

    largest_calls = sorted(call_rows, key=lambda r: float(r["maxparty_total_s"]), reverse=True)[:20]
    call_md = [
        [
            VARIANT_LABELS.get(r["variant"], r["variant"]),
            str(r["call"]),
            f"{r['payloads']}x{r['slot']}",
            f"{r['bitwidth']}:{r['s_in']} -> FFT {r['s_fft']} -> HE {r['s_out']}",
            str(r["half"]),
            fmt(float(r["alice_total_s"])),
            fmt(float(r["bob_total_s"])),
            fmt(float(r["maxparty_total_s"])),
            fmt(float(r["alice_wait_proxy_s"])),
            fmt(float(r["bob_wait_proxy_s"])),
        ]
        for r in largest_calls
    ]

    report: list[str] = []
    report.append("# MPC->CKKS 内部细粒度计时报告\n")
    report.append(f"- run root: `{args.run_root}`")
    report.append("- 只统计 `BLB_MPC2CKKS_FINE_TIMER=1` 打开的 `mpc_to_ckks` 函数内部墙钟时间。")
    report.append("- `max-party` 按 call/phase 取 Alice/Bob 较大者，是该 timer scope 的真实 wall-clock 归因，包含本地计算、通信和协议内部阻塞。")
    report.append("- `wait proxy` 只是 Alice/Bob 在同一 scope 内的时间差，用于定位时序偏移；它不是可以从真实运行时间中扣除的纯等待，也不能直接说明算法计算量改变。")
    report.append("\n## 总体 max-party")
    total_md = []
    base_total = totals.get("legacy_deg4", float("nan"))
    for variant in args.variants:
        total_md.append(
            [
                VARIANT_LABELS.get(variant, variant),
                fmt(totals[variant]),
                delta_pct(base_total, totals[variant]) if variant != "legacy_deg4" else "base",
            ]
        )
    report.append(md_table(["variant", "MPC->CKKS fine max-party s", "vs legacy"], total_md))
    report.append("\n## 按内部 phase 汇总")
    report.append(
        md_table(
            [
                "variant",
                "phase",
                "calls",
                "Alice s",
                "Bob s",
                "max-party s",
                "share",
                "Alice wait",
                "Bob wait",
            ],
            phase_md,
        )
    )
    if compare_md:
        report.append("\n## HE-opt 相对 legacy 的内部 phase 变化")
        report.append(md_table(["phase", "legacy max s", "HE-opt max s", "delta"], compare_md))
    report.append("\n## 最大单次 mpc_to_ckks 调用")
    report.append(
        md_table(
            [
                "variant",
                "call",
                "payload×slot",
                "scale path",
                "half",
                "Alice total",
                "Bob total",
                "max-party total",
                "Alice wait",
                "Bob wait",
            ],
            call_md,
        )
    )
    report.append("\n## 输出文件")
    report.append("- `mpc2ckks_fine_phase_summary.csv`")
    report.append("- `mpc2ckks_fine_call_summary.csv`")
    report.append("- `mpc2ckks_fine_phase_call_events.csv`")
    (args.out_dir / "report.md").write_text("\n".join(report) + "\n")
    print(args.out_dir / "report.md")


if __name__ == "__main__":
    main()
