#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


VARIANTS = ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]
VARIANT_LABELS = {
    "legacy_deg4": "legacy",
    "heopt_deg4": "HE-opt degree4",
    "heopt_layerwise": "HE-opt layerwise",
}


def fnum(x: str | None) -> float:
    if x is None:
        return float("nan")
    try:
        return float(x)
    except Exception:
        return float("nan")


def fmt(x: float, n: int = 2) -> str:
    if x is None or not math.isfinite(float(x)):
        return "-"
    return f"{float(x):.{n}f}"


def pct_delta(base: float, new: float) -> str:
    if not math.isfinite(base) or not math.isfinite(new) or base == 0:
        return "-"
    return f"{(new - base) / base * 100.0:+.1f}%"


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


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def classify_phase(phase: str) -> str:
    if "offline_reusable" in phase or phase.startswith("alice_stream_preprocess_pp"):
        return "offline_reusable"
    if "mpc_to_ckks" in phase:
        return "conversion_mpc_to_he"
    if "ckks_to_mpc" in phase:
        return "conversion_he_to_mpc"
    if any(
        k in phase
        for k in [
            "send",
            "recv",
            "reconstruct",
            "prepare_zero",
            "pack_",
            "output_reshape",
            "output_flatten",
        ]
    ):
        return "conversion_io_pack"
    if phase.startswith("mpc_") or "cmp" in phase or "mux" in phase or "repack" in phase:
        return "mpc_online"
    if "he_" in phase or phase.startswith("alice_"):
        return "he_core_online"
    return "other_online"


def block_from_tag(tag: str) -> str:
    if tag == "STEP2":
        return "Block2"
    if tag.startswith("BLOCK"):
        return "Block" + tag[-1]
    return tag


def parse_timer_rows(variant: str, path: Path, log_party: int) -> list[dict]:
    if not path.exists():
        return []

    rows: list[dict] = []
    current_layer: int | None = None
    layer_re = re.compile(r"^===== Bert_ckks layer (\d+) : begin")
    timer_re = re.compile(
        r"^\[BLB (STEP2|BLOCK[1345]) TIMER\] party=(\d+)"
        r"(?: layer=(\d+))? phase=([^ ]+) seconds=([0-9.eE+-]+)"
        r"(?: total=([0-9.eE+-]+))?"
        r"(?: comm_bytes=([0-9]+) rounds=([0-9]+))?"
    )
    offline_re = re.compile(
        r"^\[BLB (BLOCK[45]) OFFLINE\] phase=([^ ]+) seconds=([0-9.eE+-]+)"
    )

    for line in path.read_text(errors="ignore").splitlines():
        lm = layer_re.match(line)
        if lm:
            current_layer = int(lm.group(1))
            continue

        tm = timer_re.match(line)
        if tm:
            tag, party, layer, phase, sec, total, comm_bytes, rounds = tm.groups()
            rows.append(
                {
                    "variant": variant,
                    "log_file": path.name,
                    "log_party": log_party,
                    "party": int(party),
                    "layer": int(layer) if layer is not None else current_layer,
                    "block": block_from_tag(tag),
                    "phase": phase,
                    "category": classify_phase(phase),
                    "seconds": fnum(sec),
                    "total_since_block_start": fnum(total),
                    "comm_bytes": int(comm_bytes or 0),
                    "rounds": int(rounds or 0),
                }
            )
            continue

        om = offline_re.match(line)
        if om:
            tag, phase, sec = om.groups()
            if tag == "BLOCK5" and phase == "ln_gamma_beta_plain_encode_offline_reusable":
                continue
            rows.append(
                {
                    "variant": variant,
                    "log_file": path.name,
                    "log_party": log_party,
                    "party": log_party,
                    "layer": current_layer,
                    "block": block_from_tag(tag),
                    "phase": phase,
                    "category": "offline_reusable",
                    "seconds": fnum(sec),
                    "total_since_block_start": float("nan"),
                    "comm_bytes": 0,
                    "rounds": 0,
                }
            )
    return rows


def load_rows(run_root: Path, variants: list[str]) -> list[dict]:
    rows: list[dict] = []
    for variant in variants:
        run_dir = run_root / variant / "run"
        rows.extend(parse_timer_rows(variant, run_dir / "alice.log", 1))
        rows.extend(parse_timer_rows(variant, run_dir / "bob.log", 2))
    return rows


def layer_phase_key(row: dict) -> tuple:
    return (
        row["variant"],
        row["layer"],
        row["block"],
        row["phase"],
        row["category"],
    )


def aggregate(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    # Collapse duplicate entries for the same layer/block/phase inside each party first.
    per_key_party: dict[tuple, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    per_key_meta: dict[tuple, dict] = {}
    per_key_comm: dict[tuple, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    per_key_rounds: dict[tuple, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    per_key_counts: dict[tuple, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        key = layer_phase_key(row)
        party = int(row["party"])
        per_key_party[key][party] += float(row["seconds"])
        per_key_comm[key][party] += int(row.get("comm_bytes") or 0)
        per_key_rounds[key][party] += int(row.get("rounds") or 0)
        per_key_counts[key][party] += 1
        per_key_meta[key] = {
            "variant": row["variant"],
            "layer": row["layer"],
            "block": row["block"],
            "phase": row["phase"],
            "category": row["category"],
        }

    event_rows: list[dict] = []
    for key, party_s in sorted(per_key_party.items()):
        meta = per_key_meta[key]
        a = party_s.get(1, 0.0)
        b = party_s.get(2, 0.0)
        mx = max(a, b)
        event_rows.append(
            {
                **meta,
                "alice_s": a,
                "bob_s": b,
                "maxparty_s": mx,
                "alice_wait_proxy_s": max(0.0, mx - a),
                "bob_wait_proxy_s": max(0.0, mx - b),
                "alice_comm_bytes": per_key_comm[key].get(1, 0),
                "bob_comm_bytes": per_key_comm[key].get(2, 0),
                "alice_rounds": per_key_rounds[key].get(1, 0),
                "bob_rounds": per_key_rounds[key].get(2, 0),
                "alice_event_count": per_key_counts[key].get(1, 0),
                "bob_event_count": per_key_counts[key].get(2, 0),
            }
        )

    def sum_rows(group_fields: tuple[str, ...]) -> list[dict]:
        acc: dict[tuple, dict] = {}
        for row in event_rows:
            gkey = tuple(row[f] for f in group_fields)
            if gkey not in acc:
                acc[gkey] = {f: row[f] for f in group_fields}
                acc[gkey].update(
                    {
                        "alice_s": 0.0,
                        "bob_s": 0.0,
                        "maxparty_s": 0.0,
                        "alice_wait_proxy_s": 0.0,
                        "bob_wait_proxy_s": 0.0,
                        "alice_comm_bytes": 0,
                        "bob_comm_bytes": 0,
                        "alice_rounds": 0,
                        "bob_rounds": 0,
                        "events": 0,
                    }
                )
            dst = acc[gkey]
            for f in [
                "alice_s",
                "bob_s",
                "maxparty_s",
                "alice_wait_proxy_s",
                "bob_wait_proxy_s",
            ]:
                dst[f] += float(row[f])
            for f in ["alice_comm_bytes", "bob_comm_bytes", "alice_rounds", "bob_rounds"]:
                dst[f] += int(row[f])
            dst["events"] += 1
        return sorted(acc.values(), key=lambda r: tuple(str(r[f]) for f in group_fields))

    category_rows = sum_rows(("variant", "category"))
    block_rows = sum_rows(("variant", "block", "category"))
    phase_rows = sum_rows(("variant", "block", "phase", "category"))
    return event_rows, category_rows, block_rows, phase_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    args = ap.parse_args()

    rows = load_rows(args.run_root, args.variants)
    if not rows:
        raise SystemExit(f"no BLB timer rows found under {args.run_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_rows, category_rows, block_rows, phase_rows = aggregate(rows)

    write_csv(args.out_dir / "sync_phase_layer_events.csv", event_rows)
    write_csv(args.out_dir / "sync_category_summary.csv", category_rows)
    write_csv(args.out_dir / "sync_block_category_summary.csv", block_rows)
    write_csv(args.out_dir / "sync_phase_summary.csv", phase_rows)

    cat = {(r["variant"], r["category"]): r for r in category_rows}
    legacy = "legacy_deg4"
    categories = [
        "conversion_mpc_to_he",
        "conversion_he_to_mpc",
        "conversion_io_pack",
        "mpc_online",
        "he_core_online",
        "offline_reusable",
    ]
    cat_rows_md: list[list[str]] = []
    for category in categories:
        base = cat.get((legacy, category), {})
        base_max = float(base.get("maxparty_s", float("nan")))
        for variant in args.variants:
            r = cat.get((variant, category), {})
            if not r:
                continue
            cat_rows_md.append(
                [
                    VARIANT_LABELS.get(variant, variant),
                    category,
                    fmt(float(r["alice_s"])),
                    fmt(float(r["bob_s"])),
                    fmt(float(r["maxparty_s"])),
                    pct_delta(base_max, float(r["maxparty_s"])) if variant != legacy else "base",
                    fmt(float(r["alice_wait_proxy_s"])),
                    fmt(float(r["bob_wait_proxy_s"])),
                ]
            )

    # Largest skewed phases are usually where one side waited inside a synchronized call.
    skew_rows = sorted(
        phase_rows,
        key=lambda r: max(float(r["alice_wait_proxy_s"]), float(r["bob_wait_proxy_s"])),
        reverse=True,
    )[:20]
    skew_md = [
        [
            VARIANT_LABELS.get(r["variant"], r["variant"]),
            r["block"],
            r["phase"],
            r["category"],
            fmt(float(r["alice_s"])),
            fmt(float(r["bob_s"])),
            fmt(float(r["maxparty_s"])),
            fmt(float(r["alice_wait_proxy_s"])),
            fmt(float(r["bob_wait_proxy_s"])),
        ]
        for r in skew_rows
    ]

    block_rows_md: list[list[str]] = []
    for block in ["Block1", "Block2", "Block3", "Block4", "Block5"]:
        for category in ["conversion_mpc_to_he", "conversion_he_to_mpc", "mpc_online", "he_core_online"]:
            base = next(
                (
                    r
                    for r in block_rows
                    if r["variant"] == legacy and r["block"] == block and r["category"] == category
                ),
                None,
            )
            base_max = float(base["maxparty_s"]) if base else float("nan")
            for variant in args.variants:
                r = next(
                    (
                        x
                        for x in block_rows
                        if x["variant"] == variant and x["block"] == block and x["category"] == category
                    ),
                    None,
                )
                if not r:
                    continue
                block_rows_md.append(
                    [
                        block,
                        category,
                        VARIANT_LABELS.get(variant, variant),
                        fmt(float(r["alice_s"])),
                        fmt(float(r["bob_s"])),
                        fmt(float(r["maxparty_s"])),
                        pct_delta(base_max, float(r["maxparty_s"])) if variant != legacy else "base",
                    ]
                )

    qsigma = [
        r
        for r in phase_rows
        if r["phase"] == "mpc_to_ckks_x_sigma" or "mpc_to_ckks_x_sigma" in r["phase"]
    ]
    qsigma_md = [
        [
            VARIANT_LABELS.get(r["variant"], r["variant"]),
            r["block"],
            fmt(float(r["alice_s"])),
            fmt(float(r["bob_s"])),
            fmt(float(r["maxparty_s"])),
            fmt(float(r["alice_wait_proxy_s"])),
            fmt(float(r["bob_wait_proxy_s"])),
        ]
        for r in qsigma
    ]

    report = []
    report.append("# Conversion 双方同步口径细化报告\n")
    report.append(f"- run root: `{args.run_root}`")
    report.append(
        "- 口径说明：`Alice/Bob` 是各自日志中计到该 phase 的时间；"
        "`max-party` 是每个 layer/block/phase 先取 `max(Alice, Bob)` 再求和，"
        "用于估计同步协议的有效阶段耗时。它不是严格 wall-clock 分解，但比单边 Alice 口径更适合判断 conversion 是否真的变慢。"
    )
    report.append("- `wait proxy` 是 `max-party - party time`，主要暴露哪一方在同步调用里等待另一方。")
    report.append("\n## 按类别汇总\n")
    report.append(
        md_table(
            [
                "variant",
                "category",
                "Alice s",
                "Bob s",
                "max-party s",
                "vs legacy max",
                "Alice wait proxy",
                "Bob wait proxy",
            ],
            cat_rows_md,
        )
    )
    report.append("\n## 关键结论\n")
    for variant in [v for v in args.variants if v != legacy]:
        for category in ["conversion_mpc_to_he", "conversion_he_to_mpc"]:
            base = cat.get((legacy, category), {})
            cur = cat.get((variant, category), {})
            if not base or not cur:
                continue
            report.append(
                f"- `{VARIANT_LABELS.get(variant, variant)}` `{category}`: "
                f"Alice 单边 {fmt(float(base['alice_s']))} -> {fmt(float(cur['alice_s']))}s "
                f"({pct_delta(float(base['alice_s']), float(cur['alice_s']))}), "
                f"max-party {fmt(float(base['maxparty_s']))} -> {fmt(float(cur['maxparty_s']))}s "
                f"({pct_delta(float(base['maxparty_s']), float(cur['maxparty_s']))})."
            )
    report.append(
        "- 如果 Alice 单边上升、max-party 不升或下降，说明表格里的 conversion 增长主要是同步等待/调度归因，"
        "不是转换协议本体变慢。"
    )
    report.append("\n## Block × 类别同步口径\n")
    report.append(
        md_table(
            ["block", "category", "variant", "Alice s", "Bob s", "max-party s", "vs legacy max"],
            block_rows_md,
        )
    )
    report.append("\n## 最大 party-skew phase\n")
    report.append(
        md_table(
            [
                "variant",
                "block",
                "phase",
                "category",
                "Alice s",
                "Bob s",
                "max-party s",
                "Alice wait",
                "Bob wait",
            ],
            skew_md,
        )
    )
    if qsigma_md:
        report.append("\n## Block2 `mpc_to_ckks_x_sigma` 专项\n")
        report.append(
            md_table(
                ["variant", "block", "Alice s", "Bob s", "max-party s", "Alice wait", "Bob wait"],
                qsigma_md,
            )
        )
    report.append("\n## 输出文件\n")
    report.append("- `sync_category_summary.csv`: 类别总表")
    report.append("- `sync_block_category_summary.csv`: block × 类别表")
    report.append("- `sync_phase_summary.csv`: phase 总表")
    report.append("- `sync_phase_layer_events.csv`: layer/block/phase 事件表")
    (args.out_dir / "report.md").write_text("\n".join(report) + "\n")

    print(args.out_dir / "report.md")


if __name__ == "__main__":
    main()
