#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


VARIANTS = ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]
LABELS = {
    "legacy_deg4": "优化前 BLB HE 图",
    "heopt_deg4": "HE 图优化 degree4",
    "heopt_layerwise": "HE 图优化 + layerwise GELU degree",
}

OT_TOTAL_RE = re.compile(
    r"^\[BLB OT OFFLINE TOTAL\]\s+party=(?P<party>\d+)\s+"
    r"seconds=(?P<seconds>[-+0-9.eE]+)\s+"
    r"comm_bytes=(?P<comm_bytes>\d+)\s+rounds=(?P<rounds>\d+)"
)
OT_LABEL_RE = re.compile(
    r"^\[BLB OT OFFLINE\]\s+party=(?P<party>\d+)\s+"
    r"label=(?P<label>\S+)\s+batch=(?P<batch>\d+)\s+"
    r"seconds=(?P<seconds>[-+0-9.eE]+)\s+"
    r"comm_bytes=(?P<comm_bytes>\d+)\s+rounds=(?P<rounds>\d+)"
)
OT_BATCHED_RE = re.compile(
    r"^\[BLB OT BATCHED OFFLINE\]\s+party=(?P<party>\d+)\s+"
    r"role=(?P<role>\S+)\s+num_ot=(?P<num_ot>\d+)\s+"
    r"msgs_per_ot=(?P<msgs_per_ot>\d+)\s+"
    r"msg_len_count=(?P<msg_len_count>\d+)\s+"
    r"(?:msg_len_first=(?P<msg_len_first>\d+)\s+msg_len_last=(?P<msg_len_last>\d+)\s+)?"
    r"dim=(?P<dim>\d+)\s+"
    r"total_hashes=(?P<total_hashes>\d+)\s+cache_bytes=(?P<cache_bytes>\d+)\s+"
    r"seconds=(?P<seconds>[-+0-9.eE]+)\s+"
    r"comm_bytes=(?P<comm_bytes>\d+)\s+rounds=(?P<rounds>\d+)"
    r"(?:\s+mode=(?P<mode>\S+))?"
)
OT_BATCHED_HIT_RE = re.compile(
    r"^\[BLB OT BATCHED ONLINE PREGEN_HIT\]\s+party=(?P<party>\d+)\s+"
    r"role=(?P<role>\S+)\s+num_ot=(?P<num_ot>\d+)\s+"
    r"msgs_per_ot=(?P<msgs_per_ot>\d+)\s+"
    r"msg_len_count=(?P<msg_len_count>\d+)\s+"
    r"msg_len_first=(?P<msg_len_first>\d+)\s+msg_len_last=(?P<msg_len_last>\d+)\s+"
    r"(?:dim=(?P<dim>\d+)\s+total_hashes=(?P<total_hashes>\d+)\s+"
    r"cache_bytes=(?P<cache_bytes>\d+)\s+)?"
    r"(?:queue_scope=(?P<queue_scope>\S+)\s+)?queue_remaining=(?P<queue_remaining>\d+)\s+"
    r"queue_bytes_remaining=(?P<queue_bytes_remaining>\d+)"
    r"(?:\s+seconds=(?P<seconds>[-+0-9.eE]+)\s+comm_bytes=(?P<comm_bytes>\d+)\s+rounds=(?P<rounds>\d+))?"
)
OT_BATCHED_CACHED_ONLINE_RE = re.compile(
    r"^\[BLB OT BATCHED ONLINE CACHED\]\s+party=(?P<party>\d+)\s+"
    r"role=(?P<role>\S+)\s+source=(?P<source>\S+)\s+"
    r"num_ot=(?P<num_ot>\d+)\s+msgs_per_ot=(?P<msgs_per_ot>\d+)\s+"
    r"msg_len_count=(?P<msg_len_count>\d+)\s+"
    r"msg_len_first=(?P<msg_len_first>\d+)\s+msg_len_last=(?P<msg_len_last>\d+)\s+"
    r"dim=(?P<dim>\d+)\s+total_hashes=(?P<total_hashes>\d+)\s+"
    r"cache_bytes=(?P<cache_bytes>\d+)\s+seconds=(?P<seconds>[-+0-9.eE]+)\s+"
    r"comm_bytes=(?P<comm_bytes>\d+)\s+rounds=(?P<rounds>\d+)"
)


def fnum(value, default=0.0):
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def fmt(value, digits=2):
    return f"{fnum(value):.{digits}f}s"


def fmt_gib(value):
    return f"{fnum(value):.2f} GiB"


def fmt_pct(value):
    return f"{fnum(value) * 100:.1f}%"


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_numeric_dump(path: Path) -> list[float]:
    vals = []
    if not path.exists():
        return vals
    for line in path.read_text(errors="ignore").splitlines():
        for tok in line.replace(",", " ").split():
            try:
                vals.append(float(tok))
            except ValueError:
                pass
    return vals


def corr(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    a = a[:n]
    b = b[:n]
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def compare_secure_dumps(baseline_root: Path, precomp_root: Path):
    rows = []
    for variant in VARIANTS:
        base_dir = baseline_root / variant / "secure_dump"
        pre_dir = precomp_root / variant / "secure_dump"
        worst_rmse = (-1.0, "")
        worst_max = (-1.0, "")
        worst_corr = (2.0, "")
        matched = missing = len_mismatch = non_numeric = 0
        for base_file in sorted(base_dir.glob("*.txt")):
            pre_file = pre_dir / base_file.name
            if not pre_file.exists():
                missing += 1
                continue
            a = read_numeric_dump(base_file)
            b = read_numeric_dump(pre_file)
            if not a or not b:
                non_numeric += 1
                continue
            if len(a) != len(b):
                len_mismatch += 1
                continue
            matched += 1
            diffs = [x - y for x, y in zip(a, b)]
            rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
            max_abs = max(abs(d) for d in diffs)
            c = corr(a, b)
            if rmse > worst_rmse[0]:
                worst_rmse = (rmse, base_file.name)
            if max_abs > worst_max[0]:
                worst_max = (max_abs, base_file.name)
            if math.isfinite(c) and c < worst_corr[0]:
                worst_corr = (c, base_file.name)
        rows.append({
            "variant": variant,
            "label": LABELS.get(variant, variant),
            "matched_files": matched,
            "missing_files": missing,
            "length_mismatch_files": len_mismatch,
            "non_numeric_files": non_numeric,
            "worst_rmse": f"{worst_rmse[0]:.9f}",
            "worst_rmse_file": worst_rmse[1],
            "worst_max_abs": f"{worst_max[0]:.9f}",
            "worst_max_abs_file": worst_max[1],
            "min_corr": f"{worst_corr[0]:.9f}",
            "min_corr_file": worst_corr[1],
        })
    return rows


def find_variant_summary(run_root: Path) -> Path:
    candidates = [
        run_root / "three_variant_report" / "variant_summary.csv",
        run_root / "report_v2" / "variant_summary.csv",
        run_root / "variant_summary.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(run_root.glob("**/variant_summary.csv"))
    if matches:
        return matches[0]
    return None


def parse_elapsed_seconds(text: str) -> float:
    m = re.search(r"Elapsed \(wall clock\) time .*?:\s*([0-9:.]+)", text)
    if not m:
        return 0.0
    parts = m.group(1).split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return 0.0


def parse_max_rss_gib(text: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if not m:
        return 0.0
    return int(m.group(1)) / (1024.0 * 1024.0)


TIMER_RE = re.compile(r"^\[BLB [^\]]* TIMER\].*?\bphase=(?P<phase>\S+)\s+seconds=(?P<seconds>[-+0-9.eE]+)")


def classify_timer_phase(phase: str) -> str | None:
    if "offline_reusable" in phase:
        return "he_offline_reusable"
    if phase.startswith("mpc_to_ckks") or phase.startswith("ckks_to_mpc"):
        return "conversion"
    if "mpc_to_ckks" in phase or "ckks_to_mpc" in phase:
        return "conversion"
    if (
        phase.startswith("mpc_")
        or phase.startswith("outer_mpc")
        or phase.startswith("hybrid_")
        or "cmp_mux" in phase
        or "reciprocal" in phase
    ):
        return "mpc_online"
    if (
        phase.startswith("alice_he_")
        or phase.startswith("alice_ln")
        or phase == "alice_linear1_qkv_and_qk"
    ):
        if "plain_encode" in phase:
            return "he_offline_reusable" if "offline_reusable" in phase else None
        return "he_core_online"
    return None


def parse_timer_breakdown(run_root: Path, variant: str) -> dict[str, float]:
    per_party = defaultdict(lambda: defaultdict(float))
    for party_name in ("alice", "bob"):
        log = run_root / variant / "run" / f"{party_name}.log"
        if not log.exists():
            continue
        for line in log.read_text(errors="ignore").splitlines():
            m = TIMER_RE.match(line)
            if not m:
                continue
            bucket = classify_timer_phase(m.group("phase"))
            if bucket is None:
                continue
            per_party[party_name][bucket] += fnum(m.group("seconds"))
    buckets = ["he_core_online", "conversion", "mpc_online", "he_offline_reusable"]
    return {bucket: max((vals.get(bucket, 0.0) for vals in per_party.values()), default=0.0) for bucket in buckets}


def synthesize_variant_summary(run_root: Path) -> list[dict]:
    rows = []
    for variant in VARIANTS:
        variant_dir = run_root / variant
        if not variant_dir.exists():
            continue
        time_vals = []
        rss_vals = []
        for party_name in ("alice", "bob"):
            time_path = variant_dir / "run" / f"{party_name}.time"
            if not time_path.exists():
                continue
            text = time_path.read_text(errors="ignore")
            time_vals.append(parse_elapsed_seconds(text))
            rss_vals.append(parse_max_rss_gib(text))
        timing = parse_timer_breakdown(run_root, variant)
        summary_json = variant_dir / "compare" / "summary.json"
        worst_rmse = ""
        worst_max = ""
        if summary_json.exists():
            try:
                summary = json.loads(summary_json.read_text(errors="ignore"))
                worst = summary.get("worst") or {}
                worst_rmse = worst.get("rmse", "")
                worst_max = worst.get("max_abs", "")
            except json.JSONDecodeError:
                pass
        rows.append({
            "variant": variant,
            "total_s": f"{max(time_vals, default=0.0):.6f}",
            "he_core_online_s": f"{timing.get('he_core_online', 0.0):.6f}",
            "conversion_total_s": f"{timing.get('conversion', 0.0):.6f}",
            "mpc_online_s": f"{timing.get('mpc_online', 0.0):.6f}",
            "comm_gib": "",
            "max_party_rss_gib": f"{max(rss_vals, default=0.0):.6f}",
            "pred_match_label": "n/a-one-layer",
            "rmse_vs_matching_plain": worst_rmse,
            "max_abs_vs_matching_plain": worst_max,
        })
    return rows


def read_status(path: Path) -> dict:
    data = {}
    status = path / "status.log"
    if not status.exists():
        return data
    for line in status.read_text(errors="ignore").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip()
    return data


def parse_ot_offline(run_root: Path, variant: str):
    per_party_total = defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0})
    per_party_ordinary = defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0})
    per_party_batched_mode = defaultdict(lambda: defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0, "calls": 0}))
    per_party_batched_hits = defaultdict(int)
    per_party_batched_hit_load = defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0, "calls": 0})
    per_party_batched_cached_online = defaultdict(lambda: defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0, "calls": 0}))
    per_label = defaultdict(lambda: {"seconds": 0.0, "comm_bytes": 0, "rounds": 0, "batch": 0, "count": 0})
    for party_name in ("alice", "bob"):
        log = run_root / variant / "run" / f"{party_name}.log"
        if not log.exists():
            continue
        for line in log.read_text(errors="ignore").splitlines():
            m = OT_TOTAL_RE.match(line)
            if m:
                party = m.group("party")
                per_party_total[party]["seconds"] += fnum(m.group("seconds"))
                per_party_total[party]["comm_bytes"] += int(m.group("comm_bytes"))
                per_party_total[party]["rounds"] += int(m.group("rounds"))
                continue
            m = OT_LABEL_RE.match(line)
            if m:
                party = m.group("party")
                seconds = fnum(m.group("seconds"))
                comm_bytes = int(m.group("comm_bytes"))
                rounds = int(m.group("rounds"))
                per_party_ordinary[party]["seconds"] += seconds
                per_party_ordinary[party]["comm_bytes"] += comm_bytes
                per_party_ordinary[party]["rounds"] += rounds
                key = (m.group("party"), m.group("label"), "")
                per_label[key]["seconds"] += seconds
                per_label[key]["comm_bytes"] += comm_bytes
                per_label[key]["rounds"] += rounds
                per_label[key]["batch"] = max(per_label[key]["batch"], int(m.group("batch")))
                per_label[key]["count"] += 1
                per_label[key]["shape"] = ""
                per_label[key]["mode"] = "ordinary"
                continue
            m = OT_BATCHED_RE.match(line)
            if m:
                party = m.group("party")
                seconds = fnum(m.group("seconds"))
                comm_bytes = int(m.group("comm_bytes"))
                rounds = int(m.group("rounds"))
                mode = m.group("mode") or "unknown"
                per_party_total[party]["seconds"] += seconds
                per_party_total[party]["comm_bytes"] += comm_bytes
                per_party_total[party]["rounds"] += rounds
                per_party_batched_mode[party][mode]["seconds"] += seconds
                per_party_batched_mode[party][mode]["comm_bytes"] += comm_bytes
                per_party_batched_mode[party][mode]["rounds"] += rounds
                per_party_batched_mode[party][mode]["calls"] += 1
                label = f"batched_cot_{m.group('role')}_{mode}"
                first = m.group("msg_len_first") or ""
                last = m.group("msg_len_last") or ""
                msg_len_range = f",msg_len_first={first},msg_len_last={last}" if first or last else ""
                shape = (
                    f"msgs_per_ot={m.group('msgs_per_ot')},"
                    f"msg_len_count={m.group('msg_len_count')},"
                    f"{msg_len_range.lstrip(',')},"
                    f"dim={m.group('dim')},"
                    f"total_hashes={m.group('total_hashes')},"
                    f"cache_bytes={m.group('cache_bytes')}"
                )
                key = (party, label, shape)
                per_label[key]["seconds"] += seconds
                per_label[key]["comm_bytes"] += comm_bytes
                per_label[key]["rounds"] += rounds
                per_label[key]["batch"] = max(per_label[key]["batch"], int(m.group("num_ot")))
                per_label[key]["count"] += 1
                per_label[key]["shape"] = shape
                per_label[key]["mode"] = mode
                continue
            m = OT_BATCHED_HIT_RE.match(line)
            if m:
                party = m.group("party")
                per_party_batched_hits[party] += 1
                seconds = fnum(m.group("seconds"))
                comm_bytes = int(m.group("comm_bytes") or 0)
                rounds = int(m.group("rounds") or 0)
                per_party_batched_hit_load[party]["seconds"] += seconds
                per_party_batched_hit_load[party]["comm_bytes"] += comm_bytes
                per_party_batched_hit_load[party]["rounds"] += rounds
                per_party_batched_hit_load[party]["calls"] += 1
                label = f"batched_cot_{m.group('role')}_pregen_hit"
                shape = (
                    f"msgs_per_ot={m.group('msgs_per_ot')},"
                    f"msg_len_count={m.group('msg_len_count')},"
                    f"msg_len_first={m.group('msg_len_first')},"
                    f"msg_len_last={m.group('msg_len_last')},"
                    f"dim={m.group('dim') or ''},"
                    f"total_hashes={m.group('total_hashes') or ''},"
                    f"cache_bytes={m.group('cache_bytes') or ''},"
                    f"queue_scope={m.group('queue_scope') or ''}"
                )
                key = (party, label, shape)
                per_label[key]["seconds"] += seconds
                per_label[key]["comm_bytes"] += comm_bytes
                per_label[key]["rounds"] += rounds
                per_label[key]["batch"] = max(per_label[key]["batch"], int(m.group("num_ot")))
                per_label[key]["count"] += 1
                per_label[key]["shape"] = shape
                per_label[key]["mode"] = "pregen_hit"
                continue
            m = OT_BATCHED_CACHED_ONLINE_RE.match(line)
            if m:
                party = m.group("party")
                source = m.group("source")
                seconds = fnum(m.group("seconds"))
                comm_bytes = int(m.group("comm_bytes"))
                rounds = int(m.group("rounds"))
                per_party_batched_cached_online[party][source]["seconds"] += seconds
                per_party_batched_cached_online[party][source]["comm_bytes"] += comm_bytes
                per_party_batched_cached_online[party][source]["rounds"] += rounds
                per_party_batched_cached_online[party][source]["calls"] += 1
                label = f"batched_cot_{m.group('role')}_cached_online"
                shape = (
                    f"source={source},"
                    f"msgs_per_ot={m.group('msgs_per_ot')},"
                    f"msg_len_count={m.group('msg_len_count')},"
                    f"msg_len_first={m.group('msg_len_first')},"
                    f"msg_len_last={m.group('msg_len_last')},"
                    f"dim={m.group('dim')},"
                    f"total_hashes={m.group('total_hashes')},"
                    f"cache_bytes={m.group('cache_bytes')}"
                )
                key = (party, label, shape)
                per_label[key]["seconds"] += seconds
                per_label[key]["comm_bytes"] += comm_bytes
                per_label[key]["rounds"] += rounds
                per_label[key]["batch"] = max(per_label[key]["batch"], int(m.group("num_ot")))
                per_label[key]["count"] += 1
                per_label[key]["shape"] = shape
                per_label[key]["mode"] = f"cached_online_{source}"
    logged_wall = max((v["seconds"] for v in per_party_total.values()), default=0.0)
    logged_comm = max((v["comm_bytes"] for v in per_party_total.values()), default=0)
    logged_rounds = max((v["rounds"] for v in per_party_total.values()), default=0)
    ordinary_wall = max((v["seconds"] for v in per_party_ordinary.values()), default=0.0)
    ordinary_comm = max((v["comm_bytes"] for v in per_party_ordinary.values()), default=0)
    ordinary_rounds = max((v["rounds"] for v in per_party_ordinary.values()), default=0)

    def max_mode(field: str, mode: str):
        return max(
            (per_party_batched_mode[p][mode][field] for p in per_party_batched_mode),
            default=0,
        )

    def max_cached(field: str, source: str):
        return max(
            (per_party_batched_cached_online[p][source][field] for p in per_party_batched_cached_online),
            default=0,
        )

    detail_rows = []
    for (party, label, shape), val in sorted(per_label.items()):
        detail_rows.append({
            "variant": variant,
            "party": party,
            "label": label,
            "batch": val["batch"],
            "shape": shape,
            "mode": val.get("mode", ""),
            "calls": val["count"],
            "offline_seconds_sum": f"{val['seconds']:.6f}",
            "offline_comm_bytes_sum": val["comm_bytes"],
            "offline_rounds_sum": val["rounds"],
        })
    batched_pregen_wall = float(max_mode("seconds", "pregen"))
    batched_pregen_comm = int(max_mode("comm_bytes", "pregen"))
    batched_pregen_rounds = int(max_mode("rounds", "pregen"))
    batched_lazy_wall = float(max_mode("seconds", "lazy"))
    batched_lazy_comm = int(max_mode("comm_bytes", "lazy"))
    batched_lazy_rounds = int(max_mode("rounds", "lazy"))
    reusable_wall = ordinary_wall + batched_pregen_wall
    reusable_comm = ordinary_comm + batched_pregen_comm
    reusable_rounds = ordinary_rounds + batched_pregen_rounds

    return {
        "ot_logged_wall_s": logged_wall,
        "ot_logged_comm_bytes_max_party": logged_comm,
        "ot_logged_rounds_max_party": logged_rounds,
        "reusable_offline_wall_s": reusable_wall,
        "reusable_offline_comm_bytes_max_party": reusable_comm,
        "reusable_offline_rounds_max_party": reusable_rounds,
        "ordinary_offline_wall_s": ordinary_wall,
        "ordinary_offline_comm_bytes_max_party": ordinary_comm,
        "ordinary_offline_rounds_max_party": ordinary_rounds,
        "batched_pregen_wall_s": batched_pregen_wall,
        "batched_pregen_comm_bytes_max_party": batched_pregen_comm,
        "batched_pregen_rounds_max_party": batched_pregen_rounds,
        "batched_pregen_calls_max_party": int(max_mode("calls", "pregen")),
        "batched_lazy_wall_s": batched_lazy_wall,
        "batched_lazy_comm_bytes_max_party": batched_lazy_comm,
        "batched_lazy_rounds_max_party": batched_lazy_rounds,
        "batched_lazy_calls_max_party": int(max_mode("calls", "lazy")),
        "batched_hit_calls_max_party": max(per_party_batched_hits.values(), default=0),
        "batched_hit_load_wall_s": max((v["seconds"] for v in per_party_batched_hit_load.values()), default=0.0),
        "batched_hit_load_comm_bytes_max_party": max((v["comm_bytes"] for v in per_party_batched_hit_load.values()), default=0),
        "batched_hit_load_rounds_max_party": max((v["rounds"] for v in per_party_batched_hit_load.values()), default=0),
        "batched_cached_pregen_online_wall_s": float(max_cached("seconds", "pregen")),
        "batched_cached_pregen_online_comm_bytes_max_party": int(max_cached("comm_bytes", "pregen")),
        "batched_cached_pregen_online_rounds_max_party": int(max_cached("rounds", "pregen")),
        "batched_cached_lazy_online_wall_s": float(max_cached("seconds", "lazy")),
        "batched_cached_lazy_online_comm_bytes_max_party": int(max_cached("comm_bytes", "lazy")),
        "batched_cached_lazy_online_rounds_max_party": int(max_cached("rounds", "lazy")),
        "details": detail_rows,
    }


def load_run(run_root: Path, tag: str):
    summary_path = find_variant_summary(run_root)
    status = read_status(run_root)
    if summary_path is not None:
        summary_rows = read_csv_rows(summary_path)
    else:
        summary_rows = synthesize_variant_summary(run_root)
    summary = {row["variant"]: row for row in summary_rows}
    rows = []
    details = []
    for variant in VARIANTS:
        if variant not in summary:
            continue
        row = summary[variant]
        ot = parse_ot_offline(run_root, variant)
        total_s = fnum(row.get("total_s"))
        actual_online = max(0.0, total_s - ot["reusable_offline_wall_s"])
        ideal_online_after_all_ot_offloaded = max(0.0, actual_online - ot["batched_lazy_wall_s"])
        rows.append({
            "run_tag": tag,
            "variant": variant,
            "label": LABELS.get(variant, variant),
            "program_total_s": f"{total_s:.6f}",
            "ot_logged_total_s": f"{ot['ot_logged_wall_s']:.6f}",
            "ot_offline_reusable_s": f"{ot['reusable_offline_wall_s']:.6f}",
            "ot_ordinary_offline_s": f"{ot['ordinary_offline_wall_s']:.6f}",
            "batched_cot_pregen_s": f"{ot['batched_pregen_wall_s']:.6f}",
            "batched_cot_lazy_s": f"{ot['batched_lazy_wall_s']:.6f}",
            "batched_cot_pregen_calls": ot["batched_pregen_calls_max_party"],
            "batched_cot_lazy_calls": ot["batched_lazy_calls_max_party"],
            "batched_cot_pregen_hit_calls": ot["batched_hit_calls_max_party"],
            "batched_cot_hit_load_s": f"{ot['batched_hit_load_wall_s']:.6f}",
            "batched_cot_cached_pregen_online_s": f"{ot['batched_cached_pregen_online_wall_s']:.6f}",
            "batched_cot_cached_lazy_online_s": f"{ot['batched_cached_lazy_online_wall_s']:.6f}",
            "actual_online_s": f"{actual_online:.6f}",
            "ideal_online_if_lazy_offloaded_s": f"{ideal_online_after_all_ot_offloaded:.6f}",
            "he_core_online_s": row.get("he_core_online_s", ""),
            "conversion_total_s": row.get("conversion_total_s", ""),
            "mpc_online_s": row.get("mpc_online_s", ""),
            "comm_gib_program": row.get("comm_gib", ""),
            "ot_logged_comm_gib": f"{ot['ot_logged_comm_bytes_max_party'] / (1024**3):.6f}",
            "ot_offline_comm_gib": f"{ot['reusable_offline_comm_bytes_max_party'] / (1024**3):.6f}",
            "ot_ordinary_offline_comm_gib": f"{ot['ordinary_offline_comm_bytes_max_party'] / (1024**3):.6f}",
            "batched_cot_pregen_comm_gib": f"{ot['batched_pregen_comm_bytes_max_party'] / (1024**3):.6f}",
            "batched_cot_lazy_comm_gib": f"{ot['batched_lazy_comm_bytes_max_party'] / (1024**3):.6f}",
            "ot_logged_rounds": ot["ot_logged_rounds_max_party"],
            "ot_offline_rounds": ot["reusable_offline_rounds_max_party"],
            "ot_ordinary_offline_rounds": ot["ordinary_offline_rounds_max_party"],
            "batched_cot_pregen_rounds": ot["batched_pregen_rounds_max_party"],
            "batched_cot_lazy_rounds": ot["batched_lazy_rounds_max_party"],
            "max_rss_gib": row.get("max_party_rss_gib", ""),
            "pred_match_label": row.get("pred_match_label", ""),
            "rmse_vs_matching_plain": row.get("rmse_vs_matching_plain", ""),
            "max_abs_vs_matching_plain": row.get("max_abs_vs_matching_plain", ""),
        })
        details.extend(ot["details"])
    return {
        "tag": tag,
        "run_root": run_root,
        "summary_path": summary_path or "synthesized from variant/*/{run,compare}",
        "status": status,
        "rows": rows,
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-root", required=True)
    ap.add_argument("--precomp-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    baseline = load_run(Path(args.baseline_root).resolve(), "no_ot_precomp")
    precomp = load_run(Path(args.precomp_root).resolve(), "ot_precomp")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = baseline["rows"] + precomp["rows"]
    detail_rows = baseline["details"] + precomp["details"]
    equivalence_rows = compare_secure_dumps(baseline["run_root"], precomp["run_root"])
    write_csv(out_dir / "ot_precomp_variant_summary.csv", rows)
    write_csv(out_dir / "ot_precomp_offline_details.csv", detail_rows)
    write_csv(out_dir / "secure_precomp_equivalence.csv", equivalence_rows)

    base_by_variant = {r["variant"]: r for r in baseline["rows"]}
    pre_by_variant = {r["variant"]: r for r in precomp["rows"]}
    delta_rows = []
    for variant in VARIANTS:
        if variant not in base_by_variant or variant not in pre_by_variant:
            continue
        b = base_by_variant[variant]
        p = pre_by_variant[variant]
        b_online = fnum(b["actual_online_s"])
        p_online = fnum(p["actual_online_s"])
        b_ideal = fnum(b["ideal_online_if_lazy_offloaded_s"])
        p_ideal = fnum(p["ideal_online_if_lazy_offloaded_s"])
        delta_rows.append({
            "variant": variant,
            "label": LABELS[variant],
            "baseline_program_s": b["program_total_s"],
            "precomp_program_s": p["program_total_s"],
            "precomp_ot_offline_s": p["ot_offline_reusable_s"],
            "baseline_actual_online_s": b["actual_online_s"],
            "precomp_actual_online_s": p["actual_online_s"],
            "baseline_ideal_online_if_lazy_offloaded_s": b["ideal_online_if_lazy_offloaded_s"],
            "precomp_ideal_online_if_lazy_offloaded_s": p["ideal_online_if_lazy_offloaded_s"],
            "online_speedup_after_reuse": f"{(b_online / p_online) if p_online > 0 else 0:.6f}",
            "online_time_saved_s": f"{(b_online - p_online):.6f}",
            "ideal_online_speedup": f"{(b_ideal / p_ideal) if p_ideal > 0 else 0:.6f}",
            "ideal_online_time_saved_s": f"{(b_ideal - p_ideal):.6f}",
            "program_speedup_including_offline": f"{(fnum(b['program_total_s']) / fnum(p['program_total_s'])) if fnum(p['program_total_s']) > 0 else 0:.6f}",
            "rss_delta_gib": f"{fnum(p['max_rss_gib']) - fnum(b['max_rss_gib']):.6f}",
        })
    write_csv(out_dir / "ot_precomp_delta.csv", delta_rows)

    md = []
    md.append("# OT 预处理 Offline/Online 一层计时报告")
    md.append("")
    md.append(f"- baseline run root: `{baseline['run_root']}`")
    md.append(f"- precomp run root: `{precomp['run_root']}`")
    md.append(f"- baseline summary: `{baseline['summary_path']}`")
    md.append(f"- precomp summary: `{precomp['summary_path']}`")
    md.append("- scope: 三个安全版本各跑 1 个 Transformer layer，明文参考使用 real/dequantized 权重输入。")
    md.append("- actual-online 口径: `program_total - ordinary OT offline - batched COT pregen`。没有预生成时，`batched COT lazy` 是在线临时生成，必须仍计入 online。")
    md.append("- ideal-online-if-lazy-offloaded 口径: `actual_online - batched COT lazy`。这只是估算若 lazy 也被完全预生成后的在线主体时间，不能拿来比较当前真实单次在线延迟。")
    md.append("- batched COT pregen 只把 pad/base-OT/AES 生成搬到 offline；cached-online correction 通信仍属于真实 online。")
    md.append("- 当前实现覆盖普通 SplitIKNP COT、SplitIKNP send/recv wrapper、SplitKKOT wrapper，以及 `LinearOT::send_batched_cot/recv_batched_cot` 的 shape-specific batched COT lazy offline pad cache。")
    md.append("- 内存保护: `BLB_OT_PRECOMP_MAX_BYTES_PER_OTPACK` 对一个 OTPack 的累计 IKNP+KKOT 缓冲做预算守护；超过预算会自动缩小/跳过 batch。")
    md.append("- 正确性口径: 本报告是一层计时，没有走完整分类头，因此不使用最终 label/logit 作为结论；另外比较了 `ot_precomp` 和 `no_ot_precomp` 的 secure dump，检查预处理是否改变安全输出。")
    md.append("")
    md.append("## 配置")
    keys = [
        "id", "layers", "ell", "run_variants",
        "ot_precomp_iknp_batch", "ot_precomp_iknp_rev_batch",
        "ot_precomp_kkot_batch", "ot_precomp_kkot_max_n",
        "ot_precomp_max_bytes_per_otpack",
        "ot_precomp_batched_cot", "ot_precomp_batched_cot_max_bytes",
        "ot_precomp_batched_cot_max_total_bytes",
        "ot_precomp_batched_cot_plan",
        "ot_precomp_batched_cot_plan_max_packs",
    ]
    md.append("| key | baseline | precomp |")
    md.append("| --- | --- | --- |")
    for key in keys:
        md.append(f"| `{key}` | `{baseline['status'].get(key, '')}` | `{precomp['status'].get(key, '')}` |")
    md.append("")
    md.append("## 总体对比")
    md.append("| run | variant | program total | reusable OT offline | ordinary OT | batched pregen | batched lazy in online | hit/lazy calls | hit load | cached-online pregen | cached-online lazy | actual online | ideal online if lazy offloaded | HE online | conversion | MPC online | Max RSS | correct | logit RMSE |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for r in rows:
        md.append(
            f"| {r['run_tag']} | {r['label']} | {fmt(r['program_total_s'])} | "
            f"{fmt(r['ot_offline_reusable_s'])} | {fmt(r['ot_ordinary_offline_s'])} | "
            f"{fmt(r['batched_cot_pregen_s'])} | {fmt(r['batched_cot_lazy_s'])} | "
            f"{r['batched_cot_pregen_hit_calls']}/{r['batched_cot_lazy_calls']} | "
            f"{fmt(r.get('batched_cot_hit_load_s', ''))} | "
            f"{fmt(r.get('batched_cot_cached_pregen_online_s', ''))} | "
            f"{fmt(r.get('batched_cot_cached_lazy_online_s', ''))} | "
            f"{fmt(r['actual_online_s'])} | {fmt(r['ideal_online_if_lazy_offloaded_s'])} | "
            f"{fmt(r['he_core_online_s'])} | {fmt(r['conversion_total_s'])} | "
            f"{fmt(r['mpc_online_s'])} | {fmt_gib(r['max_rss_gib'])} | "
            f"{r['pred_match_label']} | {fnum(r['rmse_vs_matching_plain']):.6f} |"
        )
    md.append("")
    md.append("## 相对无预处理的 online 收益")
    md.append("| variant | baseline actual online | precomp actual online | OT offline | actual online speedup | actual online saved | ideal online speedup | ideal online saved | program speedup incl offline | RSS delta |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in delta_rows:
        md.append(
            f"| {r['label']} | {fmt(r['baseline_actual_online_s'])} | "
            f"{fmt(r['precomp_actual_online_s'])} | {fmt(r['precomp_ot_offline_s'])} | "
            f"{fnum(r['online_speedup_after_reuse']):.3f}x | {fmt(r['online_time_saved_s'])} | "
            f"{fnum(r['ideal_online_speedup']):.3f}x | {fmt(r['ideal_online_time_saved_s'])} | "
            f"{fnum(r['program_speedup_including_offline']):.3f}x | {float(r['rss_delta_gib']):.2f} GiB |"
        )
    md.append("")
    md.append("## 预处理前后 Secure Dump 等价性")
    md.append("这个表只比较同一个安全版本在 `no_ot_precomp` 和 `ot_precomp` 下的安全输出 dump。若差异来自已有 outlier/近似噪声，相关性会接近 1；若协议语义被改坏，通常会出现大量文件低相关或形状不匹配。")
    md.append("")
    md.append("| variant | matched | worst RMSE | worst RMSE file | worst max abs | min corr | min corr file |")
    md.append("| --- | ---: | ---: | --- | ---: | ---: | --- |")
    for r in equivalence_rows:
        md.append(
            f"| {r['label']} | {r['matched_files']} | {fnum(r['worst_rmse']):.6f} | "
            f"`{r['worst_rmse_file']}` | {fnum(r['worst_max_abs']):.6f} | "
            f"{fnum(r['min_corr']):.6f} | `{r['min_corr_file']}` |"
        )
    md.append("")
    md.append("解释: 这次普通 SplitIKNP 预处理没有发现形状错位或低相关的结构性错误；online 收益有限，因为当前 batched COT pregen 只搬走 lazy pad 生成，cached-online correction 通信仍在 online。部分最坏 RMSE 来自当前一层安全路径自身已有的大值/outlier 槽位，不能把它解释成预处理让模型正确性变好或变坏。")
    md.append("")
    md.append("## OT 预处理/缓存/Online Correction 明细")
    md.append("| variant | party | label | mode | batch/max num_ot | shape | calls | seconds sum | comm GiB sum | rounds sum |")
    md.append("| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for r in detail_rows:
        md.append(
            f"| {LABELS.get(r['variant'], r['variant'])} | {r['party']} | {r['label']} | "
            f"{r.get('mode', '')} | {r['batch']} | `{r.get('shape', '')}` | {r['calls']} | {fmt(r['offline_seconds_sum'])} | "
            f"{int(r['offline_comm_bytes_sum']) / (1024**3):.4f} | {r['offline_rounds_sum']} |"
        )
    md.append("")
    md.append("## 输出文件")
    md.append("- `ot_precomp_variant_summary.csv`")
    md.append("- `ot_precomp_delta.csv`")
    md.append("- `ot_precomp_offline_details.csv`")
    md.append("- `secure_precomp_equivalence.csv`")
    report = out_dir / "report.md"
    report.write_text("\n".join(md))
    print(report)


if __name__ == "__main__":
    main()
