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
    "heopt_deg4": "HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4",
    "heopt_layerwise": "HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree",
}

OP_FIELDS = [
    "num_rot",
    "num_ct_pt",
    "num_ct_ct",
    "num_cmul_rescale_chain",
    "num_coeff_masks_no_rescale",
    "num_rescale",
]

BLB_PAPER_THEORY_SOURCE = (
    "USENIX Security 2025 BLB paper, Table 5: "
    "https://www.usenix.org/system/files/usenixsecurity25-xu-tianshi.pdf"
)

BLB_ORIGINAL_CODE_BASELINE_SOURCE = (
    "/var/tmp/root-home/CKKS-MPC/cc/CKKS-MPC-main/SCI/tests/"
    "bert_large_bolt/perf_compare_reports/"
    "cc_original_perf_fixedpath_20260519_195354/correct_perf_report/"
    "he_kernel_events.csv"
)

BLB_PAPER_THEORY_BASELINES = {
    "QK matmulcc": {
        "paper_kernel": "Table 5 BLB Q_h K_h^T matmulcc",
        "num_rot": 640,
        "num_ct_ct": 1024,
        "notes": "Table 5 theoretical BLB count for BERT-large dimensions with s=16384; CMult. means ct-ct multiplication.",
    },
    "softmax*V matmulcc": {
        "paper_kernel": "Table 5 BLB Softmax x V_h matmulcc",
        "num_rot": 1056,
        "num_ct_ct": 2048,
        "notes": "Table 5 theoretical BLB count for BERT-large dimensions with s=16384; CMult. means ct-ct multiplication.",
    },
}

BLB_ORIGINAL_CODE_BASELINES = {
    "QK matmulcc": {
        "code_kernel": "BLB MHP-ALL matmulcc",
        "num_rot": 1006,
        "num_ct_ct": 1024,
        "num_cmul_rescale_chain": 759,
        "notes": "原始 BLB 测试代码 instrumentation 的 QK 核心 ct-ct matmul kernel 单层计数。",
    },
    "softmax*V matmulcc": {
        "code_kernel": "BLB block4 softmax_v_mhp_all",
        "num_rot": 1342,
        "num_ct_ct": 2048,
        "num_cmul_rescale_chain": 520,
        "notes": "原始 BLB 测试代码 instrumentation 的 softmax*V 核心 ct-ct matmul kernel 单层计数。",
    },
}


HE_MODULUS_AND_SCALE_CONFIG = {
    "legacy_deg4": [
        {
            "block": "Block1",
            "purpose": "FFN2 + residual + next LN part1",
            "modulus": "N=16384, slots=8192, [60,60,60,60,60]",
            "scale_flow": "legacy Block1 graph: GeLU/FFN2/residual/LN-part1 all use he4; CKKS->MPC boundary bit_out=30, s_out=13",
        },
        {
            "block": "Block2",
            "purpose": "LN part2 + Q/K/V + QK",
            "modulus": "[60,35,60,60,60,60,60,60]",
            "scale_flow": "LN x/sigma/gamma/beta -> s=10 MPC->HE; Wq/Wk/Wv scale=44; legacy high-scale QK path",
        },
        {
            "block": "Block3",
            "purpose": "softmax: MPC max/sum/reciprocal + HE exp polynomial",
            "modulus": "N=32768, [60,38,38,38,38,38,38,38,60] when BLB_LEGACY_SOFTMAX_SCALE38=1; final CKKS->MPC still exits at one remaining 60-bit prime",
            "scale_flow": "QK HE->MPC uses bit_out=20/s=11; legacy Block3 exp polynomial uses scale/primes 38 to avoid the intermittent 40-bit precision cliff while preserving the single-prime CKKS->MPC boundary; softmax output returns ell=30/s=13",
        },
        {
            "block": "Block4",
            "purpose": "softmax*V + Wo + attention residual + LN1 part1",
            "modulus": "[60,60,60,60,60,60,60]",
            "scale_flow": "legacy Block4 scale plan; LN1 output boundary ell=30/s=13",
        },
        {
            "block": "Block5",
            "purpose": "LN1 part2 + FFN1 + GeLU polynomial",
            "modulus": "[60,60,60,60,56,38,40,60]",
            "scale_flow": "degree4 polynomial; GeLU branches CKKS->MPC bit_out=30 with stage timing",
        },
    ],
    "heopt_deg4": [
        {
            "block": "Block1",
            "purpose": "FFN2 + residual + next LN part1",
            "modulus": "N=16384, slots=8192, safe coeff_modulus [60,60,60,60,60]",
            "scale_flow": "heopt_deg4 uses the Block1 safe/w38 bridge by default: GeLU=40, FFN2 weight=38, FFN2 output scale stays near 2^76 before the next-LN centering step, then returns to the normal boundary. This avoids the degree4 FFN2 bridge wrap seen with the shorter chain40/w20 path; CKKS->MPC boundary ell/s=30/13.",
        },
        {
            "block": "Block2",
            "purpose": "LN part2 + Q/K/V + QK",
            "modulus": "N=16384, slots=8192, [60,49,52,51,60]",
            "scale_flow": "half-slot MHP path: x/std 62, gamma rescale to 31, Q/K path 53/68/83->31/28; total logical slots unchanged, ciphertext count increases",
        },
        {
            "block": "Block3",
            "purpose": "softmax: MPC max/sum/reciprocal + HE exp polynomial",
            "modulus": "N=32768 by default; N=16384 when BLB_OPT_HE_HALF3/BLB_OPT_HE_HALF34 is enabled; [60,31,31,31,31,31,55,60]",
            "scale_flow": "exp power chain rescale to 31; softmax output boundary unchanged for Block4",
        },
        {
            "block": "Block4",
            "purpose": "softmax*V + fused/direct Wo BSGS + attention residual + LN1 part1",
            "modulus": "N=16384, slots=8192, [60,54,56,57,60] (drop/seal order follows user V=24 graph)",
            "scale_flow": "softmax=35, V=24, mask2=49/39, softmax*V 88->31, Wo=22, AttnOut=67, residual=67, LN mean/var final=28",
        },
        {
            "block": "Block5",
            "purpose": "LN1 part2 + FFN1 + GeLU polynomial",
            "modulus": "[60,51,31,42,31,60]",
            "scale_flow": "degree4 polynomial with optimized rescale placement; GeLU branches CKKS->MPC bit_out=30",
        },
    ],
    "heopt_layerwise": [
        {
            "block": "Block1",
            "purpose": "FFN2 + residual + next LN part1",
            "modulus": "N=16384, slots=8192, safe coeff_modulus [60,60,60,60,60]",
            "scale_flow": "layerwise also uses the Block1 safe/w38 bridge in the v2.0 correctness/performance runs. A rerun with the fast chain40/w20 bridge showed a layer1 Block1/Block2 wrap, so the heavier bridge is kept for correctness rather than reporting an invalid fast-path result.",
        },
        {
            "block": "Block2",
            "purpose": "LN part2 + Q/K/V + QK",
            "modulus": "N=16384, slots=8192, [60,49,52,51,60]",
            "scale_flow": "same as heopt_deg4",
        },
        {
            "block": "Block3",
            "purpose": "softmax: MPC max/sum/reciprocal + HE exp polynomial",
            "modulus": "N=32768 by default; N=16384 when BLB_OPT_HE_HALF3/BLB_OPT_HE_HALF34 is enabled; [60,31,31,31,31,31,55,60]",
            "scale_flow": "same as heopt_deg4",
        },
        {
            "block": "Block4",
            "purpose": "softmax*V + fused/direct Wo BSGS + attention residual + LN1 part1",
            "modulus": "N=16384, slots=8192, [60,54,56,57,60] (V=24 user graph)",
            "scale_flow": "same as heopt_deg4",
        },
        {
            "block": "Block5",
            "purpose": "LN1 part2 + FFN1 + layerwise GeLU polynomial",
            "modulus": "[60,51,31,42,31,60] plus degree-specific GeLU graph",
            "scale_flow": "MRPC stage1 layerwise degree config from configs/approx_per_dataset.json",
        },
    ],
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


def read_key_value_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(errors="ignore").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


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


def choose_plain_refs(run_root: Path) -> tuple[dict, dict, str]:
    """Return graph-matched references for degree-4 and layerwise variants."""
    fixed_deg4 = load_plain_summary(run_root / "plain_fixed_deg4")
    fixed_layerwise = load_plain_summary(run_root / "plain_fixed_layerwise")
    if fixed_deg4 and fixed_layerwise:
        return fixed_deg4, fixed_layerwise, "plain_fixed_deg4/plain_fixed_layerwise"
    deg4_poly = load_plain_summary(run_root / "plain_deg4_poly")
    layerwise = load_plain_summary(run_root / "plain_layerwise")
    if deg4_poly and layerwise:
        return deg4_poly, layerwise, "plain_deg4_poly/plain_layerwise"
    return (
        load_plain_summary(run_root / "plain_deg4"),
        layerwise,
        "plain_deg4/plain_layerwise",
    )


def detect_step_error_reference(run_root: Path) -> str:
    refs: list[str] = []
    for variant in VARIANTS:
        p = run_root / variant / "compare" / "summary.json"
        if not p.exists():
            continue
        try:
            plain_dir = Path(json.loads(p.read_text()).get("plain_dir", ""))
        except Exception:
            continue
        if not plain_dir:
            continue
        try:
            refs.append(str(plain_dir.resolve().relative_to(run_root.resolve())))
        except Exception:
            refs.append(str(plain_dir))
    if not refs:
        return "unknown; see variant compare/summary.json"
    uniq = sorted(set(refs))
    return uniq[0] if len(uniq) == 1 else ", ".join(uniq)


def parse_time_v(path: Path) -> dict:
    text = read(path)
    rss_kb = last_float(r"Maximum resident set size \(kbytes\):\s*([0-9]+)", text)
    user_s = last_float(r"User time \(seconds\):\s*([0-9.eE+-]+)", text)
    sys_s = last_float(r"System time \(seconds\):\s*([0-9.eE+-]+)", text)
    elapsed_s = float("nan")
    m = re.search(
        r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)",
        text,
    )
    if m:
        parts = [float(x) for x in m.group(1).split(":")]
        if len(parts) == 3:
            elapsed_s = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        elif len(parts) == 2:
            elapsed_s = parts[0] * 60.0 + parts[1]
        elif len(parts) == 1:
            elapsed_s = parts[0]
    return {
        "rss_kb": rss_kb,
        "rss_gib": rss_kb / (1024.0 * 1024.0) if math.isfinite(rss_kb) else float("nan"),
        "user_s": user_s,
        "sys_s": sys_s,
        "elapsed_s": elapsed_s,
    }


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


CPU_SUM_OFFLINE_PHASES = {
    "alice_inline_ffn2_weight_plain_encode_offline_reusable",
    "alice_inline_ffn2_bias_plain_encode_offline_reusable",
    "ffn1_weight_bias_plain_encode_offline_reusable",
}


def classify_phase(phase: str) -> str:
    if phase in CPU_SUM_OFFLINE_PHASES:
        return "offline_reusable_cpu_sum"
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
            category = classify_phase(phase)
            rows.append({
                "variant": variant,
                "party": 1,
                "layer": current_layer,
                "block": block_from_tag(tag),
                "phase": phase,
                "category": category,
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


def parse_he_thread_rows(variant: str, text: str) -> list[dict]:
    rows = []
    current_layer = None
    for seq, line in enumerate(text.splitlines()):
        lm = re.match(r"^===== Bert_ckks layer (\d+) : begin", line)
        if lm:
            current_layer = int(lm.group(1))
            continue
        m = re.match(r"^\[BLB HE THREADS\] ([^ ]+)(?: (.*))?$", line)
        if not m:
            continue
        component, rest = m.groups()
        row = {
            "variant": variant,
            "layer": current_layer,
            "seq": seq,
            "component": component,
            "raw": line,
        }
        for key, value in re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", rest or ""):
            row[key] = value
        rows.append(row)
    return rows


def summarize_he_thread_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["variant"], row["component"])
        item = grouped.setdefault(key, {
            "variant": row["variant"],
            "component": row["component"],
            "events": 0,
            "layers_seen": set(),
            "max_any_threads": 0,
            "max_work_items": 0,
            "max_num_cts": 0,
            "max_out_cts": 0,
            "max_product_segments": 0,
            "thread_fields": {},
            "example": row["raw"],
        })
        item["events"] += 1
        if row.get("layer") is not None:
            item["layers_seen"].add(row["layer"])
        for k, v in row.items():
            if k in {"variant", "layer", "seq", "component", "raw"}:
                continue
            try:
                iv = int(float(str(v)))
            except Exception:
                continue
            if k == "work_items":
                item["max_work_items"] = max(item["max_work_items"], iv)
            if k == "num_cts":
                item["max_num_cts"] = max(item["max_num_cts"], iv)
            if k == "out_cts":
                item["max_out_cts"] = max(item["max_out_cts"], iv)
            if k == "product_segments":
                item["max_product_segments"] = max(item["max_product_segments"], iv)
            if k == "threads" or k.endswith("_threads"):
                item["max_any_threads"] = max(item["max_any_threads"], iv)
                prev = item["thread_fields"].get(k, 0)
                item["thread_fields"][k] = max(prev, iv)
    out = []
    for item in grouped.values():
        tf = item.pop("thread_fields")
        layers = item.pop("layers_seen")
        item["layers_seen"] = len(layers)
        item["thread_fields"] = "; ".join(f"{k}={v}" for k, v in sorted(tf.items()))
        if item["max_any_threads"] >= 64:
            item["diagnosis"] = "has 64-thread HE work in this component"
        elif item["component"] == "block5_gelu_degree1_strict":
            item["diagnosis"] = "degree1 layerwise GeLU has 48 independent sign-branch ct-pt tasks; using more requires splitting inside one ciphertext"
        elif "final" in item["thread_fields"]:
            item["diagnosis"] = "final accumulation is bounded by output ciphertext count; main product loops may still use 64 threads"
        else:
            item["diagnosis"] = "bounded by available independent work items"
        out.append(item)
    return sorted(out, key=lambda r: (r["variant"], r["component"]))


def online_category_sum(timer_rows: list[dict], category: str,
                        variant: str | None = None,
                        block: str | None = None) -> float:
    return online_category_breakdown(timer_rows, category, variant, block)["maxparty_s"]


def online_category_breakdown(timer_rows: list[dict], category: str,
                              variant: str | None = None,
                              block: str | None = None) -> dict[str, float]:
    """Use protocol wall-time attribution plus a wait-skew view.

    Several phases are logged by both parties.  Summing parties double-counts,
    but Alice-only accounting can under-count when Bob is the slow side.  For
    each logical layer/block/phase, ``maxparty_s`` takes max(Alice, Bob).

    ``active_minparty_s`` is a lower-bound proxy for work once both parties
    have arrived at the phase; ``sync_wait_proxy_s`` is the residual skew.  For
    conversion phases this prevents asynchronous wait from being mistaken for
    a slower conversion algorithm.
    """
    by_key: dict[tuple, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for r in timer_rows:
        if r["category"] != category:
            continue
        if variant is not None and r["variant"] != variant:
            continue
        if block is not None and r["block"] != block:
            continue
        key = (r["variant"], r["block"], r["layer"], r["phase"], r["category"])
        by_key[key][r["party"]] += r["seconds"]
    maxparty = 0.0
    active_minparty = 0.0
    sync_wait = 0.0
    alice = 0.0
    bob = 0.0
    for party_times in by_key.values():
        a = party_times.get(1, 0.0)
        b = party_times.get(2, 0.0)
        mx = max(party_times.values())
        if 1 in party_times and 2 in party_times:
            mn = min(a, b)
        else:
            # One-sided timer events are not interactive skew; count them as
            # active work instead of creating a fake wait gap.
            mn = mx
        maxparty += mx
        active_minparty += mn
        sync_wait += max(0.0, mx - mn)
        alice += a
        bob += b
    return {
        "maxparty_s": maxparty,
        "active_minparty_s": active_minparty,
        "sync_wait_proxy_s": sync_wait,
        "alice_s": alice,
        "bob_s": bob,
    }


def offline_sum(timer_rows: list[dict], variant: str | None = None,
                block: str | None = None) -> float:
    # Reusable HE/offline timers are emitted on Alice's side in this harness.
    return sum(
        r["seconds"] for r in timer_rows
        if r["party"] == 1
        and r["category"] == "offline_reusable"
        and (variant is None or r["variant"] == variant)
        and (block is None or r["block"] == block)
    )


def offline_cpu_sum(timer_rows: list[dict], variant: str | None = None,
                    block: str | None = None) -> float:
    """Parallel plaintext-encode CPU work, not wall-clock.

    These phases are measured inside OpenMP loops with a reduction over all
    worker threads.  They are useful to estimate how much reusable plaintext
    encoding work exists, but adding them to wall-clock offline time makes
    one-shot totals physically meaningless.
    """
    return sum(
        r["seconds"] for r in timer_rows
        if r["party"] == 1
        and r["category"] == "offline_reusable_cpu_sum"
        and (variant is None or r["variant"] == variant)
        and (block is None or r["block"] == block)
    )


AGGREGATE_TIMER_PHASES = {
    # This Block3 wrapper covers the nested HE-exp and MPC softmax timers.
    # Counting it together with the nested timers double-counts online time.
    "outer_hybrid_softmax_core",
}


def is_aggregate_timer_phase(phase: str) -> bool:
    return phase in AGGREGATE_TIMER_PHASES


def mutual_online_category(phase: str) -> str | None:
    """Map a raw timer phase into one mutually-exclusive online bucket.

    The raw logs contain useful but sometimes nested timer scopes.  For the
    report's primary online decomposition we need a partition of the measured
    driver wall-clock.  Reusable-offline and aggregate wrapper scopes are not
    direct online buckets; unclassified online work is charged to MPC/protocol
    because it is control-flow, packing, protocol wait, or non-HE bookkeeping.
    """
    if is_aggregate_timer_phase(phase):
        return None
    category = classify_phase(phase)
    if category == "offline_reusable":
        return None
    if category in {
        "conversion_mpc_to_he",
        "conversion_he_to_mpc",
        "conversion_io_pack",
    }:
        return "conversion"
    if category == "he_core_online":
        return "he"
    return "mpc"


def mutual_online_breakdown(
    timer_rows: list[dict],
    step_rows: list[dict],
    variant: str,
    head_s: float = 0.0,
    driver_total_s: float | None = None,
) -> dict:
    """Return a strict HE/MPC/conversion partition of online wall-clock.

    Ground truth for online wall-clock comes from driver step timings.  Raw
    phase timers are used only as attribution weights inside each block.  This
    prevents nested timer scopes and cross-party waits from making
    ``conversion + HE + MPC`` larger than online.
    """
    block_online = defaultdict(float)
    for row in step_rows:
        if row["variant"] == variant:
            block_online[row["block"]] += row["seconds"]

    raw = defaultdict(lambda: defaultdict(float))
    raw_sub = defaultdict(lambda: defaultdict(float))
    for row in timer_rows:
        if row["variant"] != variant or row["party"] != 1:
            continue
        cat = mutual_online_category(row["phase"])
        if cat is None:
            continue
        block = row["block"]
        sec = row["seconds"]
        raw[block][cat] += sec
        if row["category"] == "conversion_mpc_to_he":
            raw_sub[block]["mpc_to_he"] += sec
        elif row["category"] == "conversion_he_to_mpc":
            raw_sub[block]["he_to_mpc"] += sec
        elif row["category"] == "conversion_io_pack":
            raw_sub[block]["conversion_io"] += sec

    by_block = {}
    total = defaultdict(float)
    total_sub = defaultdict(float)
    total_raw = 0.0
    total_scaled_out = 0.0
    total_untracked = 0.0

    for block, online in sorted(block_online.items()):
        cats = dict(raw.get(block, {}))
        raw_sum = sum(cats.values())
        total_raw += raw_sum
        if raw_sum > 0 and raw_sum > online:
            scale = online / raw_sum
            scaled = {k: v * scale for k, v in cats.items()}
            sub_scaled = {k: v * scale for k, v in raw_sub.get(block, {}).items()}
            scaled_out = raw_sum - online
            untracked = 0.0
        else:
            scale = 1.0
            scaled = dict(cats)
            sub_scaled = dict(raw_sub.get(block, {}))
            scaled_out = 0.0
            untracked = max(0.0, online - raw_sum)
            scaled["mpc"] = scaled.get("mpc", 0.0) + untracked
        conv = scaled.get("conversion", 0.0)
        he = scaled.get("he", 0.0)
        mpc = scaled.get("mpc", 0.0)
        by_block[block] = {
            "online_s": online,
            "conversion_s": conv,
            "he_s": he,
            "mpc_s": mpc,
            "phase_sum_s": conv + he + mpc,
            "raw_timer_sum_s": raw_sum,
            "scaled_out_s": scaled_out,
            "untracked_to_mpc_s": untracked,
            "scale_factor": scale,
            "mpc_to_he_s": sub_scaled.get("mpc_to_he", 0.0),
            "he_to_mpc_s": sub_scaled.get("he_to_mpc", 0.0),
            "conversion_io_s": sub_scaled.get("conversion_io", 0.0),
        }
        total["conversion"] += conv
        total["he"] += he
        total["mpc"] += mpc
        total_sub["mpc_to_he"] += sub_scaled.get("mpc_to_he", 0.0)
        total_sub["he_to_mpc"] += sub_scaled.get("he_to_mpc", 0.0)
        total_sub["conversion_io"] += sub_scaled.get("conversion_io", 0.0)
        total_scaled_out += scaled_out
        total_untracked += untracked

    online_steps = sum(block_online.values())
    head = head_s if math.isfinite(head_s) else 0.0
    total["mpc"] += head
    online_with_head = online_steps + head
    if driver_total_s is not None and math.isfinite(driver_total_s):
        overhead = max(0.0, driver_total_s - online_with_head)
        total["mpc"] += overhead
        total_untracked += overhead
        online_total = driver_total_s
    else:
        overhead = 0.0
        online_total = online_with_head

    return {
        "by_block": by_block,
        "online_s": online_total,
        "conversion_s": total["conversion"],
        "he_s": total["he"],
        "mpc_s": total["mpc"],
        "phase_sum_s": total["conversion"] + total["he"] + total["mpc"],
        "mpc_to_he_s": total_sub["mpc_to_he"],
        "he_to_mpc_s": total_sub["he_to_mpc"],
        "conversion_io_s": total_sub["conversion_io"],
        "raw_timer_sum_s": total_raw,
        "scaled_out_s": total_scaled_out,
        "untracked_to_mpc_s": total_untracked,
        "driver_overhead_to_mpc_s": overhead,
    }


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
    alice_time = parse_time_v(run_root / variant / "run" / "alice.time")
    bob_time = parse_time_v(run_root / variant / "run" / "bob.time")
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
    exact_ref = load_plain_summary(run_root / "plain_real")
    exact_logits = [float(x) for x in exact_ref.get("logits", [])]
    exact_pred = int(exact_ref.get("pred", -1)) if exact_ref else None
    rmse_exact, max_exact = rmse_max(logits, exact_logits)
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
    timer_rows = parse_timer_rows(variant, alice) + parse_timer_rows(variant, bob)
    step_rows = parse_step_rows(variant, alice)
    width_rows = parse_conversion_width_rows(variant, alice)

    offline = offline_sum(timer_rows, variant)
    offline_cpu = offline_cpu_sum(timer_rows, variant)
    raw_he_core_bd = online_category_breakdown(timer_rows, "he_core_online", variant)
    raw_he_core = raw_he_core_bd["maxparty_s"]
    raw_mpc2he_bd = online_category_breakdown(timer_rows, "conversion_mpc_to_he", variant)
    raw_he2mpc_bd = online_category_breakdown(timer_rows, "conversion_he_to_mpc", variant)
    raw_conv_io_bd = online_category_breakdown(timer_rows, "conversion_io_pack", variant)
    raw_mpc2he = raw_mpc2he_bd["maxparty_s"]
    raw_he2mpc = raw_he2mpc_bd["maxparty_s"]
    raw_conv_io = raw_conv_io_bd["maxparty_s"]
    raw_conv_active = (
        raw_mpc2he_bd["active_minparty_s"]
        + raw_he2mpc_bd["active_minparty_s"]
        + raw_conv_io_bd["active_minparty_s"]
    )
    raw_conv_wait = (
        raw_mpc2he_bd["sync_wait_proxy_s"]
        + raw_he2mpc_bd["sync_wait_proxy_s"]
        + raw_conv_io_bd["sync_wait_proxy_s"]
    )
    raw_mpc_bd = online_category_breakdown(timer_rows, "mpc_online", variant)
    raw_mpc = raw_mpc_bd["maxparty_s"]
    raw_diagnostic_timer_sum = raw_mpc2he + raw_he2mpc + raw_conv_io + raw_he_core + raw_mpc
    driver_total = (
        loop_s + head_s if math.isfinite(loop_s) and math.isfinite(head_s) else float("nan")
    )
    time_wall = max(alice_time.get("elapsed_s", float("nan")),
                    bob_time.get("elapsed_s", float("nan")))
    online = driver_total if math.isfinite(driver_total) else time_wall
    # Primary online partition.
    #
    # Use one sequential driver timeline for the additive report.  In this
    # harness Alice is the party that drives HE work and emits the ordered
    # step timers; Alice-side timer scopes therefore form the least ambiguous
    # online decomposition.  Max-party raw timers are still reported below as
    # diagnostics, but they must not be added into the primary online total:
    # max(Alice,Bob) per phase can turn protocol skew/wait into fake extra
    # conversion time.
    #
    # Conversion is only the protocol bridge itself:
    #   MPC->CKKS (`mpc_to_ckks*`) + CKKS->MPC (`ckks_to_mpc*`).
    # Packing, send/recv, local reconstruct, and uninstrumented driver work are
    # charged to MPC/protocol residual so that this is a true partition:
    #   online_driver_wall = conversion_protocol + HE_core + MPC/protocol.
    mutual = mutual_online_breakdown(timer_rows, step_rows, variant, head_s, online)
    mpc2he = raw_mpc2he_bd["alice_s"]
    he2mpc = raw_he2mpc_bd["alice_s"]
    conv_io = raw_conv_io_bd["alice_s"]
    he_core = raw_he_core_bd["alice_s"]
    conversion_total = mpc2he + he2mpc
    conversion_active = (
        raw_mpc2he_bd["active_minparty_s"]
        + raw_he2mpc_bd["active_minparty_s"]
    )
    conversion_wait = (
        raw_mpc2he_bd["sync_wait_proxy_s"]
        + raw_he2mpc_bd["sync_wait_proxy_s"]
    )
    if math.isfinite(online):
        mpc = online - conversion_total - he_core
    else:
        mpc = raw_mpc_bd["alice_s"] + conv_io
    one_shot_total = offline + online if math.isfinite(online) else float("nan")
    summary = {
        "variant": variant,
        "label": LABELS[variant],
        "alice_exit": aexit,
        "bob_exit": bexit,
        "total_s": one_shot_total,
        "one_shot_total_s": one_shot_total,
        "online_driver_wall_s": online,
        "driver_total_s": driver_total,
        "time_v_wall_s": time_wall,
        "loop_s": loop_s,
        "head_s": head_s,
        "offline_reusable_s": offline,
        "offline_plain_encode_cpu_sum_s": offline_cpu,
        "online_est_s": online,
        "offline_plus_online_check_s": one_shot_total,
        "conversion_total_s": conversion_total,
        "conversion_active_minparty_s": conversion_active,
        "conversion_sync_wait_proxy_s": conversion_wait,
        "mpc_to_he_s": mpc2he,
        "he_to_mpc_s": he2mpc,
        "conversion_io_s": conv_io,
        "he_core_online_s": he_core,
        "mpc_online_s": mpc,
        "online_phase_sum_check_s": conversion_total + he_core + mpc,
        "online_phase_residual_s": online - (conversion_total + he_core + mpc)
        if math.isfinite(online) else float("nan"),
        "mutual_raw_timer_sum_s": mutual["raw_timer_sum_s"],
        "mutual_scaled_out_s": mutual["scaled_out_s"],
        "mutual_untracked_to_mpc_s": mutual["untracked_to_mpc_s"],
        "mutual_driver_overhead_to_mpc_s": mutual["driver_overhead_to_mpc_s"],
        "raw_conversion_total_s": raw_mpc2he + raw_he2mpc,
        "raw_conversion_with_io_pack_s": raw_mpc2he + raw_he2mpc + raw_conv_io,
        "raw_conversion_active_minparty_s": raw_conv_active,
        "raw_conversion_sync_wait_proxy_s": raw_conv_wait,
        "raw_mpc_to_he_s": raw_mpc2he,
        "raw_he_to_mpc_s": raw_he2mpc,
        "raw_conversion_io_s": raw_conv_io,
        "raw_he_core_online_s": raw_he_core,
        "raw_mpc_online_s": raw_mpc,
        "alice_conversion_total_s": conversion_total,
        "alice_mpc_to_he_s": mpc2he,
        "alice_he_to_mpc_s": he2mpc,
        "alice_conversion_io_s": conv_io,
        "alice_he_core_online_s": he_core,
        "alice_mpc_timer_s": raw_mpc_bd["alice_s"],
        "raw_diagnostic_timer_sum_s": raw_diagnostic_timer_sum,
        "raw_timer_overcount_vs_online_s": raw_diagnostic_timer_sum - online
        if math.isfinite(online) else float("nan"),
        "other_online_or_unattributed_s": 0.0
        if math.isfinite(online) else float("nan"),
        "alice_max_rss_gib": alice_time["rss_gib"],
        "bob_max_rss_gib": bob_time["rss_gib"],
        "max_party_rss_gib": max(
            [x for x in [alice_time["rss_gib"], bob_time["rss_gib"]] if math.isfinite(x)]
            or [float("nan")]
        ),
        "alice_user_s": alice_time["user_s"],
        "alice_sys_s": alice_time["sys_s"],
        "bob_user_s": bob_time["user_s"],
        "bob_sys_s": bob_time["sys_s"],
        "comm_gib": comm / (1024 ** 3) if math.isfinite(comm) else float("nan"),
        "rounds": rounds,
        "secure_pred": secure_pred,
        "plain_match_pred": plain_pred,
        "plain_exact_pred": exact_pred,
        "preds_txt_pred": ref_pred_txt,
        "true_label": label,
        "pred_match_plain": int(secure_pred == plain_pred) if secure_pred is not None and plain_pred is not None else "",
        "pred_match_exact_plain": int(secure_pred == exact_pred) if secure_pred is not None and exact_pred is not None else "",
        "pred_match_preds_txt": int(secure_pred == ref_pred_txt) if secure_pred is not None and ref_pred_txt is not None else "",
        "pred_match_label": int(secure_pred == label) if secure_pred is not None and label is not None else "",
        "rmse_vs_matching_plain": rmse_plain,
        "max_abs_vs_matching_plain": max_plain,
        "rmse_vs_exact_plain": rmse_exact,
        "max_abs_vs_exact_plain": max_exact,
        "rmse_vs_preds_txt": rmse_preds,
        "max_abs_vs_preds_txt": max_preds,
        "secure_logits": json.dumps(logits),
        "matching_plain_logits": json.dumps(plain_logits),
        "exact_plain_logits": json.dumps(exact_logits),
    }
    return summary, timer_rows, step_rows, width_rows


def make_block_rows(summaries: list[dict], timer_rows: list[dict], step_rows: list[dict]) -> list[dict]:
    step_sum = defaultdict(float)
    for r in step_rows:
        step_sum[(r["variant"], r["block"])] += r["seconds"]
    # Add head as a separate MPC-only row.
    rows = []
    for s in summaries:
        variant = s["variant"]
        mutual = mutual_online_breakdown(
            timer_rows, step_rows, variant,
            s.get("head_s", 0.0),
            s.get("online_driver_wall_s", float("nan")),
        )
        mutual_blocks = mutual.get("by_block", {})
        blocks = sorted({b for (v, b) in step_sum if v == variant} |
                        {r["block"] for r in timer_rows if r["variant"] == variant})
        for block in blocks:
            total = step_sum.get((variant, block), 0.0)
            offline = offline_sum(timer_rows, variant, block)
            offline_cpu = offline_cpu_sum(timer_rows, variant, block)
            online = total
            mb = mutual_blocks.get(block, {})
            mpc2he_bd = online_category_breakdown(
                timer_rows, "conversion_mpc_to_he", variant, block)
            he2mpc_bd = online_category_breakdown(
                timer_rows, "conversion_he_to_mpc", variant, block)
            cio_bd = online_category_breakdown(
                timer_rows, "conversion_io_pack", variant, block)
            mpc2he = mpc2he_bd["alice_s"]
            he2mpc = he2mpc_bd["alice_s"]
            cio = cio_bd["alice_s"]
            conv = mpc2he + he2mpc
            conv_active = (
                mpc2he_bd["active_minparty_s"]
                + he2mpc_bd["active_minparty_s"]
            )
            conv_wait = (
                mpc2he_bd["sync_wait_proxy_s"]
                + he2mpc_bd["sync_wait_proxy_s"]
            )
            he_bd = online_category_breakdown(
                timer_rows, "he_core_online", variant, block)
            he = he_bd["alice_s"]
            raw_mpc = online_category_sum(timer_rows, "mpc_online", variant, block)
            mpc = online - conv - he
            rows.append({
                "variant": variant,
                "block": block,
                "one_shot_total_s": offline + online,
                "observed_total_s": total,
                "offline_reusable_s": offline,
                "offline_plain_encode_cpu_sum_s": offline_cpu,
                "online_est_s": online,
                "mpc_to_he_s": mpc2he,
                "he_to_mpc_s": he2mpc,
                "conversion_io_s": cio,
                "conversion_total_s": conv,
                "conversion_active_minparty_s": conv_active,
                "conversion_sync_wait_proxy_s": conv_wait,
                "he_core_online_s": he,
                "mpc_online_s": mpc,
                "online_phase_sum_check_s": conv + he + mpc,
                "online_phase_residual_s": online - (conv + he + mpc),
                "mutual_raw_timer_sum_s": mb.get("raw_timer_sum_s", conv + cio + he + raw_mpc),
                "mutual_scaled_out_s": mb.get("scaled_out_s", 0.0),
                "mutual_untracked_to_mpc_s": mb.get("untracked_to_mpc_s", mpc),
                "other_online_or_unattributed_s": 0.0,
            })
        rows.append({
            "variant": variant,
            "block": "Head(MPC)",
            "one_shot_total_s": s["head_s"],
            "observed_total_s": s["head_s"],
            "offline_reusable_s": 0.0,
            "offline_plain_encode_cpu_sum_s": 0.0,
            "online_est_s": s["head_s"],
            "mpc_to_he_s": 0.0,
            "he_to_mpc_s": 0.0,
            "conversion_io_s": 0.0,
            "conversion_total_s": 0.0,
            "conversion_active_minparty_s": 0.0,
            "conversion_sync_wait_proxy_s": 0.0,
            "he_core_online_s": 0.0,
            "mpc_online_s": s["head_s"],
            "online_phase_sum_check_s": s["head_s"],
            "online_phase_residual_s": 0.0,
            "mutual_raw_timer_sum_s": 0.0,
            "mutual_scaled_out_s": 0.0,
            "mutual_untracked_to_mpc_s": 0.0,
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
        "total_s", "online_est_s", "offline_reusable_s",
        "offline_plain_encode_cpu_sum_s", "conversion_total_s",
        "conversion_active_minparty_s", "conversion_sync_wait_proxy_s",
        "mpc_to_he_s", "he_to_mpc_s", "he_core_online_s", "mpc_online_s",
        "max_party_rss_gib", "comm_gib",
        "rmse_vs_matching_plain", "max_abs_vs_matching_plain",
        "raw_conversion_total_s", "raw_conversion_with_io_pack_s",
        "raw_he_core_online_s", "raw_mpc_online_s",
        "raw_diagnostic_timer_sum_s", "raw_timer_overcount_vs_online_s",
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


def make_conversion_diagnosis_rows(block_rows: list[dict]) -> list[dict]:
    by = {(r["variant"], r["block"]): r for r in block_rows}
    rows = []
    for block in ["Block1", "Block2", "Block3", "Block4", "Block5"]:
        deg4 = by.get(("heopt_deg4", block))
        layerwise = by.get(("heopt_layerwise", block))
        if not deg4 or not layerwise:
            continue
        conv_delta = layerwise["conversion_total_s"] - deg4["conversion_total_s"]
        mpc2he_delta = layerwise["mpc_to_he_s"] - deg4["mpc_to_he_s"]
        he2mpc_delta = layerwise["he_to_mpc_s"] - deg4["he_to_mpc_s"]
        he_delta = layerwise["he_core_online_s"] - deg4["he_core_online_s"]
        mpc_delta = layerwise["mpc_online_s"] - deg4["mpc_online_s"]
        if block == "Block2":
            reason = (
                "Block2 LN2 x/sigma MPC->CKKS uses the same N=16384, "
                "slot count, exact ring-to-field and CRT limb shape in both "
                "HE-opt variants; a positive delta here is protocol/OT/runtime "
                "skew, not extra layerwise-degree HE work."
            )
        elif block == "Block5":
            reason = (
                "Block5 is where layerwise GeLU degree changes the HE graph; "
                "conversion should stay close unless different payload scales or "
                "runtime skew dominate."
            )
        else:
            reason = (
                "No layerwise-degree-specific conversion should be introduced "
                "in this block; inspect MPC->HE/HE->MPC deltas if nonzero."
            )
        rows.append({
            "block": block,
            "heopt_deg4_conversion_s": deg4["conversion_total_s"],
            "heopt_layerwise_conversion_s": layerwise["conversion_total_s"],
            "layerwise_minus_deg4_conversion_s": conv_delta,
            "layerwise_minus_deg4_mpc_to_he_s": mpc2he_delta,
            "layerwise_minus_deg4_he_to_mpc_s": he2mpc_delta,
            "layerwise_minus_deg4_he_core_s": he_delta,
            "layerwise_minus_deg4_mpc_residual_s": mpc_delta,
            "diagnosis": reason,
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


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def op_value(row: dict, key: str) -> float:
    return fnum(row.get(key, 0) or 0)


def load_op_rows(run_root: Path, name: str) -> list[dict]:
    rows: list[dict] = []
    for variant in VARIANTS:
        path = run_root / variant / "compare" / name
        for row in read_csv_rows(path):
            out = {"variant": variant}
            out.update(row)
            rows.append(out)
    return rows


def aggregate_op_rows(rows: list[dict], keys: list[str]) -> list[dict]:
    grouped: dict[tuple, dict] = {}
    for row in rows:
        group_key = tuple(row.get(k, "") for k in keys)
        item = grouped.setdefault(group_key, {k: row.get(k, "") for k in keys})
        layers = item.setdefault("_layers", set())
        try:
            layer = int(row.get("layer", ""))
            if 0 <= layer < 12:
                layers.add(layer)
        except Exception:
            pass
        item["num_rows"] = int(item.get("num_rows", 0)) + 1
        for field in OP_FIELDS:
            item[field] = float(item.get(field, 0.0)) + op_value(row, field)
    out = []
    for item in grouped.values():
        layers = item.pop("_layers", set())
        layer_count = len(layers) or 12
        item["layer_count"] = layer_count
        for field in OP_FIELDS:
            item[f"{field}_per_layer"] = (
                item.get(field, 0.0) / layer_count if layer_count else float("nan")
            )
        out.append(item)
    return out


def make_complex_operation_tables(run_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    by_step_raw = load_op_rows(run_root, "operation_counts_by_step.csv")
    full_raw = load_op_rows(run_root, "operation_counts_full.csv")

    by_step = []
    for row in by_step_raw:
        out = dict(row)
        out["scope"] = "full_12_layer_pipeline"
        out["layer_count"] = 12
        for field in OP_FIELDS:
            value = op_value(row, field)
            out[field] = value
            out[f"{field}_per_layer"] = value / 12.0
        by_step.append(out)

    by_component = aggregate_op_rows(
        full_raw,
        ["variant", "step", "component", "source"],
    )

    kernel_compare = []
    component_by_variant = {
        (r["variant"], r["component"]): r
        for r in aggregate_op_rows(full_raw, ["variant", "component"])
    }
    for variant in VARIANTS:
        for component, paper_baseline in BLB_PAPER_THEORY_BASELINES.items():
            code_baseline = BLB_ORIGINAL_CODE_BASELINES[component]
            current = component_by_variant.get((variant, component), {})
            row = {
                "variant": variant,
                "component": component,
                "paper_kernel": paper_baseline["paper_kernel"],
                "paper_theory_source": BLB_PAPER_THEORY_SOURCE,
                "paper_theory_notes": paper_baseline["notes"],
                "original_code_kernel": code_baseline["code_kernel"],
                "original_code_baseline_source": BLB_ORIGINAL_CODE_BASELINE_SOURCE,
                "original_code_notes": code_baseline["notes"],
                "current_layer_count": current.get("layer_count", ""),
            }
            for field in ["num_rot", "num_ct_ct"]:
                paper_base = float(paper_baseline.get(field, 0.0))
                code_base = float(code_baseline.get(field, 0.0))
                cur = float(current.get(f"{field}_per_layer", float("nan")))
                row[f"paper_theory_{field}_per_layer"] = paper_base
                row[f"original_code_{field}_per_layer"] = code_base
                row[f"current_{field}_per_layer"] = cur
                row[f"current_over_paper_theory_{field}"] = (
                    cur / paper_base if paper_base and math.isfinite(cur) else float("nan")
                )
                row[f"current_over_original_code_{field}"] = (
                    cur / code_base if code_base and math.isfinite(cur) else float("nan")
                )
            field = "num_cmul_rescale_chain"
            code_base = float(code_baseline.get(field, 0.0))
            cur = float(current.get(f"{field}_per_layer", float("nan")))
            row[f"original_code_{field}_per_layer"] = code_base
            row[f"current_{field}_per_layer"] = cur
            row[f"current_over_original_code_{field}"] = (
                cur / code_base if code_base and math.isfinite(cur) else float("nan")
            )
            if variant == "legacy_deg4":
                row["difference_reason"] = "ct*ct 与论文和原始代码一致；rotation 与原始代码一致但高于论文理论值，因为代码 instrumentation 还计入实现层的 layout/mask/reduction rotations。"
            elif component == "QK matmulcc":
                row["difference_reason"] = "HE-opt 使用 N=16384/slots=8192，逻辑矩阵跨更多 ciphertext 分片；QK ct*ct 相对论文/原始代码从 1024 增至 2048，rotation 相对原始代码约 1.25x。"
            else:
                row["difference_reason"] = "HE-opt 使用 N=16384/slots=8192 且融合 direct Wo；softmax*V raw ct*ct 相对论文/原始代码从 2048 增至 4096，旧 diag->col/Wo 步骤被并入优化 kernel。"
            kernel_compare.append(row)

    return by_step, by_component, kernel_compare


KEY_ERROR_PATTERNS = [
    ("step2_lnpart2_residual", re.compile(r"^L(\d+)_step2_OUT_LNpart2_residual\.txt$")),
    ("step4_attn_out", re.compile(r"^L(\d+)_step4_OUT_x_flat_avg\.txt$")),
    ("step6_ffn1_input", re.compile(r"^L(\d+)_step6_OUT_x_array\.txt$")),
    ("step6_ffn_residual", re.compile(r"^L(\d+)_step6_OUT_ffn_residual\.txt$")),
    ("step7_post_gelu", re.compile(r"^L(\d+)_step7_OUT_post_gelu\.txt$")),
    ("step8_layer_out", re.compile(r"^L(\d+)_step8_OUT_x_flat_avg\.txt$")),
    ("step8_next_sigma", re.compile(r"^L(\d+)_step8_OUT_sigma_flat\.txt$")),
]


def load_error_rows(run_root: Path) -> list[dict]:
    rows: list[dict] = []
    for variant in VARIANTS:
        stats = run_root / variant / "compare" / "step_error_stats.csv"
        if not stats.exists():
            continue
        with stats.open(newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("name", "")
                signal = ""
                layer = row.get("layer", "")
                for label, pat in KEY_ERROR_PATTERNS:
                    m = pat.match(name)
                    if m:
                        signal = label
                        layer = m.group(1)
                        break
                if not signal and name != "final_logits_alice.txt":
                    continue
                if name == "final_logits_alice.txt":
                    signal = "final_logits"
                    layer = "final"
                rows.append({
                    "variant": variant,
                    "layer": layer,
                    "signal": signal,
                    "name": name,
                    "count": row.get("count", ""),
                    "max_abs": row.get("max_abs", ""),
                    "mean_abs": row.get("mean_abs", ""),
                    "rmse": row.get("rmse", ""),
                    "corr": row.get("corr", ""),
                    "secure_abs_max": row.get("secure_abs_max", ""),
                    "plain_abs_max": row.get("plain_abs_max", ""),
                    "rel_rmse_to_plain_rms": row.get("rel_rmse_to_plain_rms", ""),
                })
    return rows


def load_propagated_step_rows(run_root: Path) -> list[dict]:
    rows: list[dict] = []
    for variant in VARIANTS:
        corr_by_step: dict[str, dict] = {}
        stats_path = run_root / variant / "compare" / "propagated_step_error_stats.csv"
        if stats_path.exists():
            with stats_path.open(newline="") as f:
                for stat in csv.DictReader(f):
                    corr = fnum(stat.get("corr", ""))
                    if not math.isfinite(corr):
                        continue
                    step = stat.get("step", "")
                    cur = corr_by_step.get(step)
                    if cur is None or corr < cur["min_corr"]:
                        corr_by_step[step] = {
                            "min_corr": corr,
                            "min_corr_layer": stat.get("layer", ""),
                            "min_corr_name": stat.get("name", ""),
                        }
        path = run_root / variant / "compare" / "step_error_by_step_propagated.csv"
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                out = {"variant": variant}
                out.update(row)
                out.update(corr_by_step.get(row.get("step", ""), {
                    "min_corr": "",
                    "min_corr_layer": "",
                    "min_corr_name": "",
                }))
                rows.append(out)
    return rows


def summarize_error_by_layer(error_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], dict[str, float | str]] = {}
    for row in error_rows:
        if row["layer"] == "final":
            continue
        key = (row["variant"], str(row["layer"]))
        item = grouped.setdefault(key, {
            "variant": row["variant"],
            "layer": row["layer"],
            "worst_signal": "",
            "worst_rmse": -1.0,
            "worst_max_abs": -1.0,
            "step8_rmse": float("nan"),
            "step8_max_abs": float("nan"),
            "step6_post_gelu_rmse": float("nan"),
            "step6_post_gelu_max_abs": float("nan"),
            "residual_rmse": float("nan"),
            "residual_max_abs": float("nan"),
        })
        rmse = fnum(row.get("rmse"))
        max_abs = fnum(row.get("max_abs"))
        if math.isfinite(rmse) and rmse > float(item["worst_rmse"]):
            item["worst_rmse"] = rmse
            item["worst_signal"] = row["signal"]
        if math.isfinite(max_abs) and max_abs > float(item["worst_max_abs"]):
            item["worst_max_abs"] = max_abs
        if row["signal"] == "step8_layer_out":
            item["step8_rmse"] = rmse
            item["step8_max_abs"] = max_abs
        elif row["signal"] == "step7_post_gelu":
            item["step6_post_gelu_rmse"] = rmse
            item["step6_post_gelu_max_abs"] = max_abs
        elif row["signal"] == "step2_lnpart2_residual":
            item["residual_rmse"] = rmse
            item["residual_max_abs"] = max_abs
    return list(grouped.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_root / "three_variant_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    plain_deg4, plain_layerwise, plain_ref_name = choose_plain_refs(run_root)
    launch_env = read_key_value_file(run_root / "launch_env.txt")
    status_env = read_key_value_file(run_root / "status.log")
    run_env = {**status_env, **launch_env}
    step_error_ref_name = detect_step_error_reference(run_root)
    summaries, timer_rows, step_rows, width_rows = [], [], [], []
    he_thread_rows = []
    for v in VARIANTS:
        s, tr, sr, wr = summarize_variant(v, run_root, plain_deg4, plain_layerwise)
        summaries.append(s)
        timer_rows.extend(tr)
        step_rows.extend(sr)
        width_rows.extend(wr)
        he_thread_rows.extend(
            parse_he_thread_rows(v, read(run_root / v / "run" / "alice.log"))
        )

    block_rows = make_block_rows(summaries, timer_rows, step_rows)
    ratio_rows = make_ratio_rows(summaries)
    conversion_diagnosis_rows = make_conversion_diagnosis_rows(block_rows)
    width_summary = summarize_width_rows(width_rows)
    he_thread_summary = summarize_he_thread_rows(he_thread_rows)
    error_rows = load_error_rows(run_root)
    propagated_step_rows = load_propagated_step_rows(run_root)
    error_by_layer = summarize_error_by_layer(error_rows)
    complex_by_step, complex_by_component, complex_kernel_compare = (
        make_complex_operation_tables(run_root)
    )

    write_csv(out_dir / "variant_summary.csv", summaries)
    write_csv(out_dir / "block_split_by_variant.csv", block_rows)
    write_csv(out_dir / "conversion_diagnosis.csv", conversion_diagnosis_rows)
    write_csv(out_dir / "timer_phase_events.csv", timer_rows)
    write_csv(out_dir / "driver_step_events.csv", step_rows)
    write_csv(out_dir / "conversion_width_events.csv", width_rows)
    write_csv(out_dir / "conversion_width_summary.csv", width_summary)
    write_csv(out_dir / "he_thread_events.csv", he_thread_rows)
    write_csv(out_dir / "he_thread_summary.csv", he_thread_summary)
    write_csv(out_dir / "optimization_ratios.csv", ratio_rows)
    write_csv(out_dir / "error_key_signals.csv", error_rows)
    write_csv(out_dir / "propagated_step_summary_by_variant.csv", propagated_step_rows)
    write_csv(out_dir / "error_by_layer_summary.csv", error_by_layer)
    write_csv(out_dir / "complex_ops_by_step.csv", complex_by_step)
    write_csv(out_dir / "complex_ops_by_component.csv", complex_by_component)
    write_csv(out_dir / "complex_ops_kernel_vs_blb.csv", complex_kernel_compare)

    def md_summary_table() -> list[str]:
        lines = [
            "| variant | one-shot total = offline + online | reusable offline wall | plaintext encode CPU-sum diagnostic | online driver wall | conversion protocol(Alice driver) | HE core(Alice driver) | MPC/protocol residual | phase sum | residual | Max RSS/party | pred/graph/exact/label | RMSE graph | max graph | RMSE exact | max exact | comm GiB | rounds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in summaries:
            lines.append(
                f"| {s['label']} | {fmt(s['one_shot_total_s'],2)} | {fmt(s['offline_reusable_s'],2)} | "
                f"{fmt(s['offline_plain_encode_cpu_sum_s'],2)} | {fmt(s['online_est_s'],2)} | "
                f"{fmt(s['conversion_total_s'],2)} | {fmt(s['he_core_online_s'],2)} | "
                f"{fmt(s['mpc_online_s'],2)} | {fmt(s['online_phase_sum_check_s'],2)} | "
                f"{fmt(s['online_phase_residual_s'],6)} | "
                f"{fmt(s['max_party_rss_gib'],2)} GiB | "
                f"{s['secure_pred']}/{s['plain_match_pred']}/{s['plain_exact_pred']}/{s['true_label']} | "
                f"{fmt(s['rmse_vs_matching_plain'],6)} | {fmt(s['max_abs_vs_matching_plain'],6)} | "
                f"{fmt(s['rmse_vs_exact_plain'],6)} | {fmt(s['max_abs_vs_exact_plain'],6)} | "
                f"{fmt(s['comm_gib'],2)} | {fmt(s['rounds'],0)} |"
            )
        return lines

    def md_consistency_table() -> list[str]:
        lines = [
            "| variant | offline + online | one-shot total | one-shot residual | conversion + HE + MPC | online driver wall | online residual |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in summaries:
            offline_online = s["offline_reusable_s"] + s["online_est_s"]
            phase_sum = s["conversion_total_s"] + s["he_core_online_s"] + s["mpc_online_s"]
            lines.append(
                f"| {s['label']} | {fmt(offline_online,6)} | {fmt(s['one_shot_total_s'],6)} | "
                f"{fmt(s['one_shot_total_s'] - offline_online,9)} | "
                f"{fmt(phase_sum,6)} | {fmt(s['online_est_s'],6)} | "
                f"{fmt(s['online_est_s'] - phase_sum,9)} |"
            )
        return lines

    def md_timer_diagnostic_table() -> list[str]:
        lines = [
	            "| variant | online driver wall | raw conversion protocol wall | raw conversion I/O/pack | raw HE core timer | raw MPC timer | raw conversion+HE+MPC | raw overcount vs online | scaled-out nested timer | untracked assigned to MPC |",
	            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in summaries:
            lines.append(
                f"| {s['label']} | {fmt(s['online_est_s'],2)} | "
	                f"{fmt(s['raw_conversion_total_s'],2)} | "
	                f"{fmt(s['raw_conversion_io_s'],2)} | "
	                f"{fmt(s['raw_he_core_online_s'],2)} | {fmt(s['raw_mpc_online_s'],2)} | "
                f"{fmt(s['raw_diagnostic_timer_sum_s'],2)} | "
                f"{fmt(s['raw_timer_overcount_vs_online_s'],2)} | "
                f"{fmt(s['mutual_scaled_out_s'],2)} | "
                f"{fmt(s['mutual_untracked_to_mpc_s'],2)} |"
            )
        return lines

    def md_conversion_diagnosis_table() -> list[str]:
        lines = [
            "| block | heopt degree4 conversion | heopt layerwise conversion | layerwise - degree4 | MPC->HE delta | HE->MPC delta | HE core delta | MPC residual delta | diagnosis |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in conversion_diagnosis_rows:
            lines.append(
                f"| {r['block']} | {fmt(r['heopt_deg4_conversion_s'],2)} | "
                f"{fmt(r['heopt_layerwise_conversion_s'],2)} | "
                f"{fmt(r['layerwise_minus_deg4_conversion_s'],2)} | "
                f"{fmt(r['layerwise_minus_deg4_mpc_to_he_s'],2)} | "
                f"{fmt(r['layerwise_minus_deg4_he_to_mpc_s'],2)} | "
                f"{fmt(r['layerwise_minus_deg4_he_core_s'],2)} | "
                f"{fmt(r['layerwise_minus_deg4_mpc_residual_s'],2)} | "
                f"{r['diagnosis']} |"
            )
        return lines

    def md_he_thread_table() -> list[str]:
        lines = [
            "| variant | component | events | layers | max any threads | max work_items | num_cts/out_cts | product segments | thread fields | diagnosis |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
        ]
        for r in he_thread_summary:
            lines.append(
                f"| {r['variant']} | {r['component']} | {r['events']} | "
                f"{r['layers_seen']} | {r['max_any_threads']} | "
                f"{r['max_work_items']} | {r['max_num_cts']}/{r['max_out_cts']} | "
                f"{r['max_product_segments']} | `{r['thread_fields']}` | "
                f"{r['diagnosis']} |"
            )
        return lines

    def md_ratio_table() -> list[str]:
        keep = {
            "total_s", "online_est_s", "offline_reusable_s",
            "offline_plain_encode_cpu_sum_s",
            "conversion_total_s", "he_core_online_s", "mpc_online_s",
            "max_party_rss_gib",
            "rmse_vs_matching_plain",
        }
        metric_display = {
            "total_s": "one_shot_total_s",
            "online_est_s": "online_driver_wall_s",
            "offline_plain_encode_cpu_sum_s": "plaintext_encode_cpu_sum_diagnostic",
        }
        lines = ["| comparison | metric | before | after | speedup | reduction |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"]
        for r in ratio_rows:
            if r["metric"] not in keep:
                continue
            metric = metric_display.get(r["metric"], r["metric"])
            lines.append(
                f"| {r['comparison']} | {metric} | {fmt(r['before'],4)} | "
                f"{fmt(r['after'],4)} | {fmt(r['speedup_before_over_after'],3)}x | "
                f"{fmt(r['reduction_pct'],2)}% |"
            )
        return lines

    def md_timer_diagnostic_ratio_table() -> list[str]:
        keep = {
            "raw_conversion_total_s", "raw_he_core_online_s", "raw_mpc_online_s",
            "raw_diagnostic_timer_sum_s", "raw_timer_overcount_vs_online_s",
        }
        lines = ["| comparison | raw diagnostic metric | before | after | speedup | reduction |",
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
                 "| block | one-shot block total | online block wall | reusable offline wall | plaintext encode CPU-sum diagnostic | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in block_rows:
            if r["variant"] != variant:
                continue
            lines.append(
                f"| {r['block']} | {fmt(r['one_shot_total_s'],2)} | "
                f"{fmt(r['online_est_s'],2)} | {fmt(r['offline_reusable_s'],2)} | "
                f"{fmt(r['offline_plain_encode_cpu_sum_s'],2)} | "
                f"{fmt(r['conversion_total_s'],2)} | "
                f"{fmt(r['he_core_online_s'],2)} | "
                f"{fmt(r['mpc_online_s'],2)} | "
                f"{fmt(r['online_phase_sum_check_s'],2)} | "
                f"{fmt(r['online_phase_residual_s'],6)} | "
                f"{fmt(r['mutual_raw_timer_sum_s'],2)} | "
                f"{fmt(r['mutual_scaled_out_s'],2)} | "
                f"{fmt(r['mutual_untracked_to_mpc_s'],2)} |"
            )
        return lines

    def md_complex_ops_table() -> list[str]:
        totals: dict[str, dict[str, float]] = {}
        for row in complex_by_step:
            item = totals.setdefault(row["variant"], {field: 0.0 for field in OP_FIELDS})
            for field in OP_FIELDS:
                item[field] += fnum(row.get(field, 0))
        lines = [
            "| variant | rot total | rot/layer | ct*ct total | ct*ct/layer | ct*pt total | ct*pt/layer | cmul+rescale total | masks total | rescale est total |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for variant in VARIANTS:
            t = totals.get(variant, {})
            lines.append(
                f"| {variant} | {fmt(t.get('num_rot', float('nan')),1)} | "
                f"{fmt(t.get('num_rot', float('nan')) / 12.0,1)} | "
                f"{fmt(t.get('num_ct_ct', float('nan')),1)} | "
                f"{fmt(t.get('num_ct_ct', float('nan')) / 12.0,1)} | "
                f"{fmt(t.get('num_ct_pt', float('nan')),1)} | "
                f"{fmt(t.get('num_ct_pt', float('nan')) / 12.0,1)} | "
                f"{fmt(t.get('num_cmul_rescale_chain', float('nan')),1)} | "
                f"{fmt(t.get('num_coeff_masks_no_rescale', float('nan')),1)} | "
                f"{fmt(t.get('num_rescale', float('nan')),1)} |"
            )
        return lines

    def md_complex_ops_step_table() -> list[str]:
        lines = [
            "| variant | step | operation | rot/layer | ct*ct/layer | ct*pt/layer | cmul+rescale/layer | masks/layer | rescale est/layer |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in sorted(complex_by_step, key=lambda r: (r["variant"], r.get("step", ""))):
            lines.append(
                f"| {row['variant']} | {row.get('step','')} | {row.get('operation','')} | "
                f"{fmt(fnum(row.get('num_rot_per_layer')),1)} | "
                f"{fmt(fnum(row.get('num_ct_ct_per_layer')),1)} | "
                f"{fmt(fnum(row.get('num_ct_pt_per_layer')),1)} | "
                f"{fmt(fnum(row.get('num_cmul_rescale_chain_per_layer')),1)} | "
                f"{fmt(fnum(row.get('num_coeff_masks_no_rescale_per_layer')),1)} | "
                f"{fmt(fnum(row.get('num_rescale_per_layer')),1)} |"
            )
        return lines

    def md_kernel_compare_table() -> list[str]:
        lines = [
            "| variant | kernel | paper rot | code rot | current rot/layer | current/paper rot | current/code rot | paper ct*ct | code ct*ct | current ct*ct/layer | current/paper ct*ct | current/code ct*ct | code cmul-chain | current cmul-chain/layer | reason |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in complex_kernel_compare:
            lines.append(
                f"| {row['variant']} | {row['component']} | "
                f"{fmt(row['paper_theory_num_rot_per_layer'],1)} | "
                f"{fmt(row['original_code_num_rot_per_layer'],1)} | "
                f"{fmt(row['current_num_rot_per_layer'],1)} | "
                f"{fmt(row['current_over_paper_theory_num_rot'],2)}x | "
                f"{fmt(row['current_over_original_code_num_rot'],2)}x | "
                f"{fmt(row['paper_theory_num_ct_ct_per_layer'],1)} | "
                f"{fmt(row['original_code_num_ct_ct_per_layer'],1)} | "
                f"{fmt(row['current_num_ct_ct_per_layer'],1)} | "
                f"{fmt(row['current_over_paper_theory_num_ct_ct'],2)}x | "
                f"{fmt(row['current_over_original_code_num_ct_ct'],2)}x | "
                f"{fmt(row['original_code_num_cmul_rescale_chain_per_layer'],1)} | "
                f"{fmt(row['current_num_cmul_rescale_chain_per_layer'],1)} | "
                f"{row['difference_reason']} |"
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
    md.append("- variants: 优化前 BLB HE 图、HE 图优化(Block4 V=24 + fused/direct Wo BSGS)、HE 图优化(Block4 V=24 + fused/direct Wo BSGS) + layerwise GELU degree")
    md.append(
        "- thread/config highlights: "
        f"CPU={run_env.get('CPU_THREADS', run_env.get('cpu_threads', 'unknown'))}, "
        f"HE={run_env.get('HE_THREADS', run_env.get('he_threads', 'unknown'))}, "
        f"MPC={run_env.get('MPC_THREADS', run_env.get('mpc_threads', 'unknown'))}, "
        f"Alice OMP={run_env.get('ALICE_OMP_NUM_THREADS', run_env.get('alice_omp_num_threads', 'unknown'))}, "
        f"Bob OMP={run_env.get('BOB_OMP_NUM_THREADS', run_env.get('bob_omp_num_threads', 'unknown'))}."
    )
    md.append(
        "- head/pooler tanh: formal runs use secure Chebyshev polynomial "
        f"`BLB_HEAD_TANH_POLY={run_env.get('BLB_HEAD_TANH_POLY', run_env.get('head_tanh_poly', '1'))}`, "
        f"clip `{run_env.get('BLB_HEAD_TANH_POLY_CLIP', run_env.get('head_tanh_poly_clip', '10'))}`, "
        f"degree `{run_env.get('BLB_HEAD_TANH_POLY_DEGREE', run_env.get('head_tanh_poly_degree', '31'))}`, "
        f"coefficient scale `{run_env.get('BLB_HEAD_TANH_POLY_SCALE', run_env.get('head_tanh_poly_scale', '20'))}`, "
        f"head `(ell,s)=({run_env.get('BLB_HEAD_ELL', run_env.get('head_ell', '30'))},"
        f"{run_env.get('BLB_HEAD_SCALE', run_env.get('head_scale', '13'))})`. "
        "The diagnostic `BLB_HEAD_TANH_REVEAL_ORACLE` is not enabled in this report."
    )
    debug_dump_mode = run_env.get('BLB_CKKS_DEBUG_DUMP', run_env.get('ckks_debug_dump', '0'))
    run_compare_mode = run_env.get('RUN_COMPARE', run_env.get('run_compare', '0'))
    reveal_ffn2_mode = run_env.get('BLB_REVEAL_FFN2', run_env.get('reveal_ffn2', '0'))
    if str(debug_dump_mode) != "0":
        measurement_note = (
            "This is a correctness-oriented run: per-layer OUT reveal/dump/compare "
            "is enabled, so wall-clock includes debug reveal/I/O overhead.  Use a "
            "separate `BLB_CKKS_DEBUG_DUMP=0 RUN_COMPARE=0` run for pure performance."
        )
    else:
        measurement_note = (
            "This is a performance-oriented run: per-layer reveal/dump is disabled, "
            "so debug I/O is not charged to online time. `RUN_COMPARE=1` only runs "
            "post-run comparison on dumped final logits/available traces and is not "
            "included in the reported HE/MPC online timers."
        )
    md.append(
        "- measurement mode: "
        f"`BLB_CKKS_DEBUG_DUMP={debug_dump_mode}`, "
        f"`BLB_REVEAL_FFN2={reveal_ffn2_mode}`, "
        f"`RUN_COMPARE={run_compare_mode}`. "
        + measurement_note
    )
    md.append("- v2.0 correctness guard: legacy Block3 uses the scale38 single-prime chain; both HE-opt variants use the Block1 safe/w38 bridge because the fast chain40/w20 bridge can wrap at the cross-layer FFN2 -> next-LN boundary on this input. This adds Block1 bridge cost but preserves correctness for the reported performance mode.")
    md.append(f"- graph-matched correctness reference: `{plain_ref_name}`")
    md.append("- exact-model reference: `plain_real`，仅用于衡量安全 fixed/integer 图相对 real-valued exact GELU BERT 的模型/量化/近似误差；不用于判断 HE packing 或协议实现是否正确。")
    md.append(f"- step-error trace reference: `{step_error_ref_name}`")
    md.append("- 统一时间口径: `one-shot total = reusable offline timer + online driver wall`，表示一次不摊销推理从可复用 offline 准备到 online 安全推理完成的总耗时。")
    md.append("- online 口径: `online driver wall` 是安全推理 harness 的在线段墙钟时间，来自 12 层 loop + MPC head；旧报告中的 `program wall-clock` 实际就是这个 online 段，不能再当成 offline+online 总时间。")
    md.append("- offline 口径: `reusable offline wall` 只统计可解释为墙钟的 plaintext/mask/preprocess 等可复用准备工作；OpenMP 并行区内 reduction 得到的 plaintext encode 秒数是各线程 CPU-work 求和，单独列为 `plaintext encode CPU-sum diagnostic`，不参与 `one-shot total` 求和。")
    md.append("- online 互斥归因口径: 以 `online driver wall` 作为真实 online 墙钟；conversion/HE core 采用 Alice driver 顺序 timer，因为 Alice 是 HE 侧执行者并按 driver 顺序记录 scope。未显式覆盖的 pack/send/recv/wait/control-flow 统一归入 `MPC/protocol residual`，因此主表中 `conversion + HE core + MPC` 严格等于 `online driver wall`。")
    md.append("- raw timer 诊断口径: `raw_*` 字段保留 per-phase max(Alice,Bob)、min-party active 和 wait-skew proxy，用于定位哪一方等待或哪一个 scope 嵌套；raw 字段不能与主 online 字段混加，也不能直接作为端到端加速分母。")
    md.append("- conversion 拆分: 主表的 conversion 只包含 MPC->CKKS 与 CKKS->MPC 协议桥；conversion I/O/pack、local reconstruct 和协议调度等待作为 MPC/protocol residual。`active_minparty` 只是双方重叠执行下界，`sync_wait_proxy=max-party-min-party` 只是等待/不同步诊断。")
    md.append("- 统计修复: `L*_step2_OUT_qkv_0___Q_row_0_.txt` 是 Block2 内部 Q-row probe，不是 forward-boundary 输出；本报告的逐 step 传播误差不再让它代表 step2。`head_step1_OUT_h12__post_final_LN__CLS_row.txt` 若实际 dump 为 128x768 全量张量，误差统计只取 pooler 真正消费的 CLS 768 维，避免用全 token 平均值低估 head/pooler 前误差。graph correctness 默认使用 `plain_fixed_deg4/plain_fixed_layerwise`，同时保留 `plain_real` exact-model 误差，避免把 fixed 安全图和 real 浮点图直接相减。")
    md.append("- head/pooler 正确性修复: 默认 head tanh 使用安全限幅后的 Chebyshev 路径：先把 pooler h99 夹到 `[-10,10]`，再做多项式近似。最近一次诊断显示 layerwise 的 h99 可到约 `22`，无界 Chebyshev 会区间外外推并把 h100/logits 放大到百万级；legacy tanh 虽然有界，但在小值区间也会给出错误符号/幅度。clipped Chebyshev 保持 tanh 输出有界，同时覆盖观测到的 h99 超范围情况。")
    md.append("")
    md.append("## 总览")
    md.extend(md_summary_table())
    md.append("")
    md.append("### 一致性校验")
    md.append("下表是本报告采用的可加口径校验：`offline + online = one-shot total`，且 `conversion + HE core + MPC = online driver wall`。residual 只应为 0 或浮点舍入误差。")
    md.extend(md_consistency_table())
    md.append("")
    md.append("### Raw Timer 诊断")
    md.append("下表展示旧口径 raw nested/max-party timer 与互斥归因之间的差异。`raw overcount vs online` 只用于诊断，不参与端到端加速结论。")
    md.extend(md_timer_diagnostic_table())
    md.append("")
    md.append("### Conversion 差异诊断")
    md.append("下表只比较两个 HE-opt 变体。它用于回答 layerwise conversion 为什么可能比 degree4 大：若差异集中在 Block2 的 MPC->HE，而 Block2 两个变体使用相同 N、slot、模数链和 LN2 x/sigma 转换形状，则该差异不是 layerwise degree 引入了额外转换，而是 conversion 协议/OT/runtime skew。")
    md.extend(md_conversion_diagnosis_table())
    md.append("")
    md.append("当前 conversion 的主要优化点：")
    md.append("- `MPC->CKKS exact ring-to-field` 在每个 CRT limb 上都需要把 `MSB` 和 `wrap` 的 BoolArray 转成 `Z_p` share；这部分由 OT/KKOT 主导，N 变小、slot 减半并不会自动保证 conversion 减半。")
    md.append("- 代码已将 `blb_bool_to_field_share` 的 per-element message allocation 改为连续内存，去掉大量 20 万级 `new/delete` allocator 抖动；这不改变协议结果，也不增加 HE/MPC 计算图。")
    md.append("- 后续可继续验证的 online conversion 优化是：为 `kkot[0]`/IKNP 打开足够的 reusable OT precompute，或重写 boolean-to-field 为跨 limb batched 协议。前者把成本转入 reusable offline，后者可能减少总协议量但需要单独正确性证明。")
    md.append("")
    md.append("### HE 线程利用率")
    md.append("下表来自运行日志中的 `[BLB HE THREADS]` 行。`max any threads=64` 表示该 component 至少有一个 HE parallel region 使用 64 线程；小于 64 通常不是环境限制，而是独立 work item 数本身不足。")
    md.extend(md_he_thread_table())
    md.append("")
    md.append("## 优化比例")
    md.extend(md_ratio_table())
    md.append("")
    md.append("### Raw Timer 诊断优化比例")
    md.append("这些 raw 指标只用于解释原始 timer scope 内部变化；主结论以互斥 `conversion_total_s/he_core_online_s/mpc_online_s` 和 `online_driver_wall_s` 为准。")
    md.extend(md_timer_diagnostic_ratio_table())
    md.append("")
    md.append("## HE 复杂操作数量与 BLB 论文/原始测试口径对比")
    md.append("复杂操作统计只覆盖 HE 侧重操作：rotation、ct*ct、ct*pt、ct/plain multiply+rescale chain、coefficient mask、rescale。加法、明文 encode、metadata-only mod-switch 不计入。")
    md.append("下面第一张表是完整 12 层 HE pipeline 总量；`/layer` 是除以 12 后的单层平均。它包含 QKV、QK、softmax exp、softmax*V/Wo、FFN1、GeLU、FFN2、下一层 Block1 LN 等，不等同于论文中单个核心 kernel 的复杂度。")
    md.extend(md_complex_ops_table())
    md.append("")
    md.append("### 按 Step 的单层平均复杂操作")
    md.extend(md_complex_ops_step_table())
    md.append("")
    md.append("### Paper 指标推导方法")
    md.append(f"paper 指标来自 BLB 论文 Table 5 的 BLB 列：`{BLB_PAPER_THEORY_SOURCE}`。这里只取论文明确列出的两个核心 ct-ct kernel：`Q_h K_h^T` 对应本报告的 `QK matmulcc`，`Softmax x V_h` 对应 `softmax*V matmulcc`。")
    md.append("论文 Table 5 中 `Rot.` 直接映射为本报告的 `num_rot`；`CMult.` 是 ciphertext-ciphertext multiplication，映射为 `num_ct_ct`。因此 paper 单层指标为：QK `Rot=640, ct*ct=1024`；softmax*V `Rot=1056, ct*ct=2048`。")
    md.append("注意：论文 Table 5 没有给 `num_cmul_rescale_chain`、`ct*pt`、coefficient mask、rescale、完整 pipeline 总量，也没有给原始代码 instrumentation 中额外 layout/mask/reduction rotation 的细分。因此这些字段不能标为 paper 指标。")
    md.append("")
    md.append("### 核心 Kernel 三口径对比")
    md.append(f"`code` 口径来自原始 BLB 性能测试代码输出的单层 kernel 计数：`{BLB_ORIGINAL_CODE_BASELINE_SOURCE}`。它与当前 instrumentation 更可比；其中 ct*ct 与论文一致，但 rotation 高于论文理论表，因为实现计数还包含 layout、mask、reduction 等 CKKS 具体步骤。")
    md.extend(md_kernel_compare_table())
    md.append("")
    md.append("差异原因总结：")
    md.append("- `legacy_deg4` 的 QK/softmax*V ct*ct 与论文 Table 5 和原始 BLB 代码一致；rotation 与原始代码一致但高于 paper 理论值，这是论文理论操作表和代码 instrumentation 口径不同导致的。")
    md.append("- 两个 HE-opt 版本使用 `N=16384, slots=8192`。相对原始 BLB full-slot `slots=16384`，同样逻辑矩阵需要更多 ciphertext 分片，所以 QK 的 `ct*ct` 从 1024/layer 变 2048/layer，softmax*V 从 2048/layer 变 4096/layer；但单个 N=16384 HE op 更便宜，所以总 HE online 仍下降。")
    md.append("- HE-opt Block4 将原 legacy 的 `softmax*V + diag->col repack + Wo BSGS` 改为 fused/direct Wo 路径，因此 rotation/mask 不能逐项按旧步骤相减；应比较完整 Block4 时间和完整 kernel 输出。")
    md.append("- `heopt_layerwise` 的 GeLU 复杂度按实际 MRPC schedule `[1,1,1,1,1,4,1,1,1,1,1,1]` 统计：degree1 层不再计入 degree4 power-chain 的 ct*ct，因此它的 Block5 GeLU ct*ct 低于全 degree4。")
    md.append("")
    md.append("## 按 Block 拆分")
    md.append("Block 表中的 conversion、HE core、MPC 是互斥 online 归因，三者与 `online block wall` 的 residual 应接近 0；raw timer sum/scaled out/untracked->MPC 用于说明嵌套与未覆盖部分。")
    for v in VARIANTS:
        md.extend(md_block_table(v))
    md.append("")
    md.append("## Forward-Boundary 逐 Step 误差")
    md.append("这里使用 `propagated_step_error_stats.csv/step_error_by_step_propagated.csv`，只统计会传入下一步的 forward-boundary 张量；内部诊断 probe（例如 Block2 的 `Q_row_0`）不会进入本表。")
    md.append("| variant | step | domain | worst RMSE layer/name | RMSE | max_abs | rel RMSE/plain RMS | min corr | min corr layer/name |")
    md.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    step_order = {f"step{i}": i for i in range(1, 9)}
    for r in sorted(propagated_step_rows, key=lambda x: (x["variant"], step_order.get(x.get("step", ""), 99))):
        md.append(
            f"| {r['variant']} | {r.get('step','')} | {r.get('compute_domain','')} | "
            f"L{r.get('worst_layer','')}/{r.get('worst_name','')} | "
            f"{fmt(fnum(r.get('rmse_weighted')),6)} | {fmt(fnum(r.get('max_abs')),6)} | "
            f"{fmt(fnum(r.get('rel_rmse_to_plain_rms')),6)} | {fmt(fnum(r.get('min_corr')),6)} | "
            f"L{r.get('min_corr_layer','')}/{r.get('min_corr_name','')} |"
        )
    md.append("")
    md.append("## HE 模数链与 Scale 配置")
    md.append("| variant | block | purpose | modulus chain | scale / conversion boundary |")
    md.append("| --- | --- | --- | --- | --- |")
    for variant in VARIANTS:
        for row in HE_MODULUS_AND_SCALE_CONFIG[variant]:
            md.append(
                f"| {variant} | {row['block']} | {row['purpose']} | "
                f"`{row['modulus']}` | {row['scale_flow']} |"
            )
    md.append("")
    md.append("## 逐层关键误差")
    md.append("完整明细见 `error_key_signals.csv`；这里列每层最终输出、post-GeLU 和 Block2 residual 的 RMSE/max_abs。")
    md.append("| variant | layer | worst signal | worst rmse | worst max_abs | step8 rmse | step8 max_abs | post_gelu rmse | residual rmse |")
    md.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(error_by_layer, key=lambda x: (x["variant"], int(x["layer"]))):
        md.append(
            f"| {r['variant']} | {r['layer']} | {r['worst_signal']} | "
            f"{fmt(r['worst_rmse'],6)} | {fmt(r['worst_max_abs'],6)} | "
            f"{fmt(r['step8_rmse'],6)} | {fmt(r['step8_max_abs'],6)} | "
            f"{fmt(r['step6_post_gelu_rmse'],6)} | {fmt(r['residual_rmse'],6)} |"
        )
    md.append("")
    md.append("## 转换位宽/scale 摘要")
    md.append("完整事件见 `conversion_width_events.csv`，聚合见 `conversion_width_summary.csv`。下表只展示 heopt+degree 中主要转换 payload。")
    md.extend(width_preview)
    md.append("")
    md.append("## 输出文件")
    for name in [
        "variant_summary.csv",
        "block_split_by_variant.csv",
        "conversion_diagnosis.csv",
        "optimization_ratios.csv",
        "conversion_width_events.csv",
        "conversion_width_summary.csv",
        "he_thread_events.csv",
        "he_thread_summary.csv",
        "timer_phase_events.csv",
        "driver_step_events.csv",
        "propagated_step_summary_by_variant.csv",
        "error_key_signals.csv",
        "error_by_layer_summary.csv",
        "complex_ops_by_step.csv",
        "complex_ops_by_component.csv",
        "complex_ops_kernel_vs_blb.csv",
    ]:
        md.append(f"- `{name}`")
    (out_dir / "report.md").write_text("\n".join(md))
    print(out_dir / "report.md")


if __name__ == "__main__":
    main()
