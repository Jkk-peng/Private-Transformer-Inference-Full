#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


VARIANTS = ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]
LABELS = {
    "legacy_deg4": "优化前 BLB HE 图 + degree4",
    "heopt_deg4": "HE 图优化 + degree4",
    "heopt_layerwise": "HE 图优化 + layerwise degree",
}

STEP_BLOCK = {
    1: "MPC_LN_pre_QKV",
    2: "Block2",
    3: "Block3",
    4: "Block4",
    5: "MPC_LN_pre_FFN1",
    6: "Block5",
    7: "MPC_GeLU_mux",
    8: "Block1",
}


def fnum(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def fmt(x: float, n: int = 3) -> str:
    if x is None or not math.isfinite(float(x)):
        return "nan"
    x = float(x)
    if abs(x) >= 1000:
        return f"{x:.1f}"
    return f"{x:.{n}f}"


def read(path: Path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def last_float(pattern: str, text: str) -> float:
    vals = re.findall(pattern, text, re.M)
    return fnum(vals[-1]) if vals else float("nan")


def last_int(pattern: str, text: str):
    vals = re.findall(pattern, text, re.M)
    return int(vals[-1]) if vals else None


def parse_logits(text: str) -> list[float]:
    vals = []
    for _, v in re.findall(r"logit\[(\d+)\] = ([0-9.eE+-]+)", text):
        vals.append(float(v))
    if vals:
        return vals[-2:] if len(vals) >= 2 else vals
    return []


def load_plain_summary(path: Path) -> dict:
    p = path / "plain_trace_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def rmse_max(a: list[float], b: list[float]) -> tuple[float, float]:
    if not a or not b or len(a) != len(b):
        return float("nan"), float("nan")
    diffs = [x - y for x, y in zip(a, b)]
    return math.sqrt(sum(d * d for d in diffs) / len(diffs)), max(abs(d) for d in diffs)


def speedup(old: float, new: float) -> float:
    if not math.isfinite(old) or not math.isfinite(new) or new <= 0:
        return float("nan")
    return old / new


def reduction(old: float, new: float) -> float:
    if not math.isfinite(old) or not math.isfinite(new) or old == 0:
        return float("nan")
    return (old - new) / old * 100.0


def classify_phase(phase: str) -> str:
    if "offline_reusable" in phase or phase.startswith("alice_stream_preprocess_pp"):
        return "offline_reusable"
    if "mpc_to_ckks" in phase:
        return "conversion_mpc_to_he"
    if "ckks_to_mpc" in phase:
        return "conversion_he_to_mpc"
    if any(k in phase for k in [
        "send", "recv", "reconstruct", "prepare_zero", "pack_",
        "output_reshape", "output_flatten",
    ]):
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


def parse_timer_rows(variant: str, text: str) -> list[dict]:
    rows = []
    current_layer = None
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
    for line in text.splitlines():
        lm = layer_re.match(line)
        if lm:
            current_layer = int(lm.group(1))
            continue
        tm = timer_re.match(line)
        if tm:
            tag, party, layer, phase, sec, total, cbytes, rounds = tm.groups()
            category = classify_phase(phase)
            rows.append({
                "variant": variant,
                "party": int(party),
                "layer": int(layer) if layer is not None else current_layer,
                "block": block_from_tag(tag),
                "phase": phase,
                "category": category,
                "seconds": fnum(sec),
                "total_since_block_start": fnum(total),
                "comm_bytes": int(cbytes or 0),
                "rounds": int(rounds or 0),
            })
            continue
        om = offline_re.match(line)
        if om:
            tag, phase, sec = om.groups()
            if tag == "BLOCK5" and phase == "ln_gamma_beta_plain_encode_offline_reusable":
                continue
            rows.append({
                "variant": variant,
                "party": 1,
                "layer": current_layer,
                "block": block_from_tag(tag),
                "phase": phase,
                "category": "offline_reusable",
                "seconds": fnum(sec),
                "total_since_block_start": float("nan"),
                "comm_bytes": 0,
                "rounds": 0,
            })
    return rows


def parse_step_rows(variant: str, text: str) -> list[dict]:
    out = []
    for m in re.finditer(r"^\[layer (\d+)\] step(\d+) .*? ([0-9.eE+-]+)s$", text, re.M):
        layer, step, sec = int(m.group(1)), int(m.group(2)), fnum(m.group(3))
        out.append({
            "variant": variant,
            "layer": layer,
            "step": step,
            "block": STEP_BLOCK.get(step, f"step{step}"),
            "seconds": sec,
        })
    return out


def parse_conversion_width_rows(variant: str, text: str) -> list[dict]:
    rows = []
    current_layer = None
    seq = 0
    for line in text.splitlines():
        lm = re.match(r"^===== Bert_ckks layer (\d+) : begin", line)
        if lm:
            current_layer = int(lm.group(1))
            continue

        m = re.match(
            r"^\[BLB (BLOCK[14]) MPC2CKKS DETAIL\] party=(\d+) layer=(\d+) "
            r"payload=([^ ]+) seconds=([0-9.eE+-]+) comm_bytes=([-0-9]+) "
            r"rounds=([-0-9]+) counter_reset=([01]) rows=([0-9]+) "
            r"bitwidth=([0-9]+) s_in=([0-9]+) s_out=([0-9]+) "
            r"encode_ell=([-0-9]+)",
            line,
        )
        if m:
            tag, party, layer, payload, sec, comm, rounds, reset, nrows, bitw, s_in, s_out, enc = m.groups()
            rows.append({
                "variant": variant,
                "direction": "MPC->HE",
                "block": block_from_tag(tag),
                "layer": int(layer),
                "payload": payload,
                "seconds": fnum(sec),
                "comm_bytes": int(comm),
                "rounds": int(rounds),
                "counter_reset": int(reset),
                "rows_or_pts": int(nrows),
                "ell_in": int(bitw),
                "ell_ext_or_encode": int(enc),
                "s_in": int(s_in),
                "s_fft": "",
                "s_out": int(s_out),
                "note": "detail",
            })
            continue

        m = re.match(
            r"^\[BLB BLOCK4 MPC2CKKS DETAIL\] party=(\d+) layer=(\d+) "
            r"payload=([^ ]+) seconds=([0-9.eE+-]+) comm_bytes=([-0-9]+) "
            r"rounds=([-0-9]+) counter_reset=([01]) rows=([0-9]+) "
            r"bitwidth=([0-9]+) s_in=([0-9]+) s_out=([0-9]+) "
            r"encode_ell=([-0-9]+)",
            line,
        )
        if m:
            party, layer, payload, sec, comm, rounds, reset, nrows, bitw, s_in, s_out, enc = m.groups()
            rows.append({
                "variant": variant,
                "direction": "MPC->HE",
                "block": "Block4",
                "layer": int(layer),
                "payload": payload,
                "seconds": fnum(sec),
                "comm_bytes": int(comm),
                "rounds": int(rounds),
                "counter_reset": int(reset),
                "rows_or_pts": int(nrows),
                "ell_in": int(bitw),
                "ell_ext_or_encode": int(enc),
                "s_in": int(s_in),
                "s_fft": "",
                "s_out": int(s_out),
                "note": "detail",
            })
            continue

        m = re.match(
            r"^\[BLB BLOCK5 CKKS2MPC\] party=(\d+) layer=(\d+) payload=([^ ]+) "
            r"pts=([0-9]+).*? bit_out=([0-9]+) s_in=([0-9]+) "
            r"s_fft=([0-9]+) s_out=([0-9]+) half=([01])",
            line,
        )
        if m:
            party, layer, payload, pts, bit_out, s_in, s_fft, s_out, half = m.groups()
            rows.append({
                "variant": variant,
                "direction": "HE->MPC",
                "block": "Block5",
                "layer": int(layer),
                "payload": payload,
                "seconds": "",
                "comm_bytes": "",
                "rounds": "",
                "counter_reset": "",
                "rows_or_pts": int(pts),
                "ell_in": int(bit_out),
                "ell_ext_or_encode": "",
                "s_in": int(s_in),
                "s_fft": int(s_fft),
                "s_out": int(s_out),
                "note": f"half={half}",
            })
            continue

        m = re.match(
            r"^\[BLB CKKS2MPC PARAM\] party=(\d+) call=([^ ]+) bit_out=([0-9]+) "
            r"l_FFT=([0-9]+) s_in=([0-9]+) s_fft=([0-9]+) s_out=([0-9]+) "
            r"scale_shift=([0-9]+) pre_shift_ell=([0-9]+) half=([01])",
            line,
        )
        if m:
            party, call, bit_out, l_fft, s_in, s_fft, s_out, shift, pre, half = m.groups()
            rows.append({
                "variant": variant,
                "direction": "HE->MPC",
                "block": "",
                "layer": current_layer,
                "payload": call,
                "seconds": "",
                "comm_bytes": "",
                "rounds": "",
                "counter_reset": "",
                "rows_or_pts": "",
                "ell_in": int(bit_out),
                "ell_ext_or_encode": int(l_fft),
                "s_in": int(s_in),
                "s_fft": int(s_fft),
                "s_out": int(s_out),
                "note": f"scale_shift={shift};pre_shift_ell={pre};half={half}",
            })
            continue

        m = re.match(
            r"^in mpc_to_ckks, slot, Q, bitwidth, s_in, s_out:"
            r"([0-9]+),([0-9]+),([0-9]+),([0-9]+),([0-9]+)",
            line,
        )
        if m:
            slot, q, bitw, s_in, s_out = m.groups()
            seq += 1
            rows.append({
                "variant": variant,
                "direction": "MPC->HE",
                "block": "",
                "layer": current_layer,
                "payload": f"generic_mpc_to_ckks_{seq}",
                "seconds": "",
                "comm_bytes": "",
                "rounds": "",
                "counter_reset": "",
                "rows_or_pts": "",
                "ell_in": int(bitw),
                "ell_ext_or_encode": "",
                "s_in": int(s_in),
                "s_fft": "",
                "s_out": int(s_out),
                "note": f"slot={slot};Q={q}",
            })
            continue
    return rows


def summarize_variant(
    variant: str,
    run_root: Path,
    plain_deg4: dict,
    plain_layerwise: dict,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    alice = read(run_root / variant / "run" / "alice.log")
    bob = read(run_root / variant / "run" / "bob.log")
    aexit = read(run_root / variant / "run" / "alice.exit").strip()
    bexit = read(run_root / variant / "run" / "bob.exit").strip()
    logits = parse_logits(alice)
    final_file = run_root / variant / "secure_dump" / "final_logits_alice.txt"
    if final_file.exists():
        vals = [float(x.strip()) for x in final_file.read_text().splitlines() if x.strip()]
        if vals:
            logits = vals
    plain_ref = plain_layerwise if variant == "heopt_layerwise" else plain_deg4
    plain_logits = [float(x) for x in plain_ref.get("logits", [])]
    plain_pred = int(plain_ref.get("pred", -1)) if plain_ref else None
    rmse_plain, max_plain = rmse_max(logits, plain_logits)
    secure_pred = last_int(r"> Predicted class = (\d+)", alice)
    ref_pred_txt = last_int(r"> Reference logits \(preds\.txt\): \[[^\]]+\], pred=(-?\d+)", alice)
    label = last_int(r"> True label = (\d+)", alice)
    rmse_preds = last_float(r"> Logit error vs preds\.txt: rmse=([0-9.eE+-]+)", alice)
    max_preds = last_float(
        r"> Logit error vs preds\.txt: rmse=[0-9.eE+-]+ max_abs=([0-9.eE+-]+)",
        alice,
    )
    loop_s = last_float(r"> 12-layer loop done in ([0-9.eE+-]+)s", alice)
    head_s = last_float(r"> head wall time: ([0-9.eE+-]+)s", alice)
    end = re.findall(r"> end-to-end n_comm=([0-9.eE+-]+) n_rounds=([0-9.eE+-]+)", alice)
    comm = fnum(end[-1][0]) if end else float("nan")
    rounds = fnum(end[-1][1]) if end else float("nan")
    timer_rows = parse_timer_rows(variant, alice)
    step_rows = parse_step_rows(variant, alice)
    width_rows = parse_conversion_width_rows(variant, alice)

    offline = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "offline_reusable")
    he_core = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "he_core_online")
    mpc2he = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "conversion_mpc_to_he")
    he2mpc = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "conversion_he_to_mpc")
    conv_io = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "conversion_io_pack")
    mpc = sum(r["seconds"] for r in timer_rows if r["party"] == 1 and r["category"] == "mpc_online")
    total = loop_s + head_s if math.isfinite(loop_s) and math.isfinite(head_s) else float("nan")
    online = total - offline if math.isfinite(total) else float("nan")
    summary = {
        "variant": variant,
        "label": LABELS[variant],
        "alice_exit": aexit,
        "bob_exit": bexit,
        "total_s": total,
        "loop_s": loop_s,
        "head_s": head_s,
        "offline_reusable_s": offline,
        "online_est_s": online,
        "conversion_total_s": mpc2he + he2mpc + conv_io,
        "mpc_to_he_s": mpc2he,
        "he_to_mpc_s": he2mpc,
        "conversion_io_s": conv_io,
        "he_core_online_s": he_core,
        "mpc_online_s": mpc,
        "other_online_or_unattributed_s": online - (mpc2he + he2mpc + conv_io + he_core + mpc)
        if math.isfinite(online) else float("nan"),
        "comm_gib": comm / (1024 ** 3) if math.isfinite(comm) else float("nan"),
        "rounds": rounds,
        "secure_pred": secure_pred,
        "plain_match_pred": plain_pred,
        "preds_txt_pred": ref_pred_txt,
        "true_label": label,
        "pred_match_plain": int(secure_pred == plain_pred) if secure_pred is not None and plain_pred is not None else "",
        "pred_match_preds_txt": int(secure_pred == ref_pred_txt) if secure_pred is not None and ref_pred_txt is not None else "",
        "pred_match_label": int(secure_pred == label) if secure_pred is not None and label is not None else "",
        "rmse_vs_matching_plain": rmse_plain,
        "max_abs_vs_matching_plain": max_plain,
        "rmse_vs_preds_txt": rmse_preds,
        "max_abs_vs_preds_txt": max_preds,
        "secure_logits": json.dumps(logits),
        "matching_plain_logits": json.dumps(plain_logits),
    }
    return summary, timer_rows, step_rows, width_rows


def make_block_rows(summaries: list[dict], timer_rows: list[dict], step_rows: list[dict]) -> list[dict]:
    step_sum = defaultdict(float)
    for r in step_rows:
        step_sum[(r["variant"], r["block"])] += r["seconds"]
    cat_sum = defaultdict(float)
    for r in timer_rows:
        if r["party"] != 1:
            continue
        cat_sum[(r["variant"], r["block"], r["category"])] += r["seconds"]
    # Add head as a separate MPC-only row.
    rows = []
    for s in summaries:
        variant = s["variant"]
        blocks = sorted({b for (v, b) in step_sum if v == variant} | {b for (v, b, _) in cat_sum if v == variant})
        for block in blocks:
            total = step_sum.get((variant, block), 0.0)
            offline = cat_sum.get((variant, block, "offline_reusable"), 0.0)
            mpc2he = cat_sum.get((variant, block, "conversion_mpc_to_he"), 0.0)
            he2mpc = cat_sum.get((variant, block, "conversion_he_to_mpc"), 0.0)
            cio = cat_sum.get((variant, block, "conversion_io_pack"), 0.0)
            he = cat_sum.get((variant, block, "he_core_online"), 0.0)
            mpc = cat_sum.get((variant, block, "mpc_online"), 0.0)
            online = max(0.0, total - offline)
            rows.append({
                "variant": variant,
                "block": block,
                "observed_total_s": total,
                "offline_reusable_s": offline,
                "online_est_s": online,
                "mpc_to_he_s": mpc2he,
                "he_to_mpc_s": he2mpc,
                "conversion_io_s": cio,
                "conversion_total_s": mpc2he + he2mpc + cio,
                "he_core_online_s": he,
                "mpc_online_s": mpc,
                "other_online_or_unattributed_s": online - (mpc2he + he2mpc + cio + he + mpc),
            })
        rows.append({
            "variant": variant,
            "block": "Head(MPC)",
            "observed_total_s": s["head_s"],
            "offline_reusable_s": 0.0,
            "online_est_s": s["head_s"],
            "mpc_to_he_s": 0.0,
            "he_to_mpc_s": 0.0,
            "conversion_io_s": 0.0,
            "conversion_total_s": 0.0,
            "he_core_online_s": 0.0,
            "mpc_online_s": s["head_s"],
            "other_online_or_unattributed_s": 0.0,
        })
    return rows


def make_ratio_rows(summaries: list[dict]) -> list[dict]:
    by = {r["variant"]: r for r in summaries}
    rows = []
    pairs = [
        ("legacy_deg4", "heopt_deg4", "HE 图优化 vs 优化前"),
        ("legacy_deg4", "heopt_layerwise", "HE 图+degree 优化 vs 优化前"),
        ("heopt_deg4", "heopt_layerwise", "degree 优化增量 vs HE 图优化"),
    ]
    metrics = [
        "total_s", "online_est_s", "offline_reusable_s", "conversion_total_s",
        "mpc_to_he_s", "he_to_mpc_s", "he_core_online_s", "mpc_online_s",
        "rmse_vs_matching_plain", "max_abs_vs_matching_plain",
    ]
    for a, b, label in pairs:
        for m in metrics:
            rows.append({
                "comparison": label,
                "metric": m,
                "before": by[a].get(m, float("nan")),
                "after": by[b].get(m, float("nan")),
                "speedup_before_over_after": speedup(by[a].get(m, float("nan")), by[b].get(m, float("nan"))),
                "reduction_pct": reduction(by[a].get(m, float("nan")), by[b].get(m, float("nan"))),
            })
    return rows


def summarize_width_rows(width_rows: list[dict]) -> list[dict]:
    seen = {}
    for r in width_rows:
        key = (
            r["variant"], r["direction"], r.get("block", ""), r["payload"],
            r.get("ell_in", ""), r.get("ell_ext_or_encode", ""),
            r.get("s_in", ""), r.get("s_fft", ""), r.get("s_out", ""),
        )
        item = seen.setdefault(key, {**r, "count": 0, "seconds_sum": 0.0})
        item["count"] += 1
        try:
            item["seconds_sum"] += float(r.get("seconds") or 0.0)
        except Exception:
            pass
    return list(seen.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_root / "three_variant_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    plain_deg4 = load_plain_summary(run_root / "plain_deg4")
    plain_layerwise = load_plain_summary(run_root / "plain_layerwise")
    summaries, timer_rows, step_rows, width_rows = [], [], [], []
    for v in VARIANTS:
        s, tr, sr, wr = summarize_variant(v, run_root, plain_deg4, plain_layerwise)
        summaries.append(s)
        timer_rows.extend(tr)
        step_rows.extend(sr)
        width_rows.extend(wr)

    block_rows = make_block_rows(summaries, timer_rows, step_rows)
    ratio_rows = make_ratio_rows(summaries)
    width_summary = summarize_width_rows(width_rows)

    write_csv(out_dir / "variant_summary.csv", summaries)
    write_csv(out_dir / "block_split_by_variant.csv", block_rows)
    write_csv(out_dir / "timer_phase_events.csv", timer_rows)
    write_csv(out_dir / "driver_step_events.csv", step_rows)
    write_csv(out_dir / "conversion_width_events.csv", width_rows)
    write_csv(out_dir / "conversion_width_summary.csv", width_summary)
    write_csv(out_dir / "optimization_ratios.csv", ratio_rows)

    def md_summary_table() -> list[str]:
        lines = [
            "| variant | total | offline | online | conversion | MPC->HE | HE->MPC | HE core online | MPC online | pred/plain/label | RMSE plain | max plain | comm GiB | rounds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for s in summaries:
            lines.append(
                f"| {s['label']} | {fmt(s['total_s'],2)} | {fmt(s['offline_reusable_s'],2)} | "
                f"{fmt(s['online_est_s'],2)} | {fmt(s['conversion_total_s'],2)} | "
                f"{fmt(s['mpc_to_he_s'],2)} | {fmt(s['he_to_mpc_s'],2)} | "
                f"{fmt(s['he_core_online_s'],2)} | {fmt(s['mpc_online_s'],2)} | "
                f"{s['secure_pred']}/{s['plain_match_pred']}/{s['true_label']} | "
                f"{fmt(s['rmse_vs_matching_plain'],6)} | {fmt(s['max_abs_vs_matching_plain'],6)} | "
                f"{fmt(s['comm_gib'],2)} | {fmt(s['rounds'],0)} |"
            )
        return lines

    def md_ratio_table() -> list[str]:
        keep = {"total_s", "online_est_s", "conversion_total_s", "he_core_online_s", "rmse_vs_matching_plain"}
        lines = ["| comparison | metric | before | after | speedup | reduction |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"]
        for r in ratio_rows:
            if r["metric"] not in keep:
                continue
            lines.append(
                f"| {r['comparison']} | {r['metric']} | {fmt(r['before'],4)} | "
                f"{fmt(r['after'],4)} | {fmt(r['speedup_before_over_after'],3)}x | "
                f"{fmt(r['reduction_pct'],2)}% |"
            )
        return lines

    def md_block_table(variant: str) -> list[str]:
        lines = [f"### {LABELS[variant]}",
                 "| block | observed | offline | online | conversion | HE core online | MPC online | other |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in block_rows:
            if r["variant"] != variant:
                continue
            lines.append(
                f"| {r['block']} | {fmt(r['observed_total_s'],2)} | {fmt(r['offline_reusable_s'],2)} | "
                f"{fmt(r['online_est_s'],2)} | {fmt(r['conversion_total_s'],2)} | "
                f"{fmt(r['he_core_online_s'],2)} | {fmt(r['mpc_online_s'],2)} | "
                f"{fmt(r['other_online_or_unattributed_s'],2)} |"
            )
        return lines

    # Keep the width table compact in markdown; full data is in CSV.
    width_preview = []
    interesting = []
    for r in width_summary:
        if r["variant"] == "heopt_layerwise" and (
            r["payload"] in {"x_array", "gelu_poly_flat", "gelu_poly_neg_flat", "ffn_residual"}
            or r["direction"] == "MPC->HE"
        ):
            interesting.append(r)
    interesting = interesting[:30]
    width_preview.extend([
        "| variant | direction | block | payload | count | ell | ext/encode | s_in | s_fft | s_out |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in interesting:
        width_preview.append(
            f"| {r['variant']} | {r['direction']} | {r.get('block','')} | {r['payload']} | "
            f"{r.get('count','')} | {r.get('ell_in','')} | {r.get('ell_ext_or_encode','')} | "
            f"{r.get('s_in','')} | {r.get('s_fft','')} | {r.get('s_out','')} |"
        )

    md = []
    md.append("# 三配置真实权重端到端性能与正确性报告")
    md.append("")
    md.append(f"- run root: `{run_root}`")
    md.append("- scope: MRPC real weights/input, 12 encoder layers + MPC classifier head")
    md.append("- variants: 优化前 BLB HE 图、HE 图优化、HE 图优化 + layerwise GELU degree")
    md.append("- online 口径: `total - reusable offline`；offline 只统计日志中明确标出的可复用 plaintext/weight/mask/preprocess 阶段。")
    md.append("")
    md.append("## 总览")
    md.extend(md_summary_table())
    md.append("")
    md.append("## 优化比例")
    md.extend(md_ratio_table())
    md.append("")
    md.append("## 按 Block 拆分")
    for v in VARIANTS:
        md.extend(md_block_table(v))
        md.append("")
    md.append("## 转换位宽/scale 摘要")
    md.append("完整事件见 `conversion_width_events.csv`，聚合见 `conversion_width_summary.csv`。下表只展示 heopt+degree 中主要转换 payload。")
    md.extend(width_preview)
    md.append("")
    md.append("## 输出文件")
    for name in [
        "variant_summary.csv",
        "block_split_by_variant.csv",
        "optimization_ratios.csv",
        "conversion_width_events.csv",
        "conversion_width_summary.csv",
        "timer_phase_events.csv",
        "driver_step_events.csv",
    ]:
        md.append(f"- `{name}`")
    (out_dir / "report.md").write_text("\n".join(md))
    print(out_dir / "report.md")


if __name__ == "__main__":
    main()
