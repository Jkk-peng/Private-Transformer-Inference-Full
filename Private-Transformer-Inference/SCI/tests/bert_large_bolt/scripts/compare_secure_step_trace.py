#!/usr/bin/env python3
"""Compare secure debug dumps against plaintext step trace dumps."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
from typing import Iterable

import numpy as np


STEP_META = {
    "step1": ("MPC", "LN nonlinear: reciprocal sqrt/broadcast; layer0 identity skip"),
    "step2": ("HE Block2", "LN_part2 + QKV ct-pt matmul + QK ct-ct matmul"),
    "step3": (
        "Hybrid Block3 (MPC+HE)",
        "softmax: MPC max/domain clamp/sum/reciprocal with HE power-exp",
    ),
    "step4": ("HE Block4", "softmax*V ct-ct + Wo ct-pt + attention residual + LN1 part1"),
    "step5": ("MPC", "LN1 nonlinear reciprocal sqrt/broadcast"),
    "step6": ("HE Block5", "LN1_part2 + FFN1 ct-pt + GeLU polynomial ct-ct"),
    "step7": ("MPC", "GeLU compare/mux selection output"),
    "step8": ("HE Block1 bridge", "FFN2 ct-pt + FFN residual + next LN2 part1"),
    "head_step1": ("MPC head", "final LN2 part2"),
    "head_step3": ("MPC head", "pooler 768x768 secure matmul + bias"),
    "head_step4": ("MPC head", "tanh approximation"),
    "logits": ("MPC head", "classifier secure dot products + reveal"),
}


HE_CONFIGS = [
    {
        "he_config": "he1/block2",
        "steps": "step2",
        "poly_N": 32768,
        "slots": 16384,
        "coeff_modulus_bits": "[60,35,60,60,60,60,60,60]",
        "input_scale": 44,
        "weight_scale": 44,
        "mask_scale": 54,
        "bias_scale": 44,
        "output_boundary": "QK ell/s=20/11; V,residual ell/s=30/13",
    },
    {
        "he_config": "he_softmax/block3",
        "steps": "step3 HE exp path when enabled",
        "poly_N": 32768,
        "slots": 16384,
        "coeff_modulus_bits": "[60,40,40,40,40,40,40,40,60]",
        "input_scale": 40,
        "weight_scale": 40,
        "mask_scale": 40,
        "bias_scale": 40,
        "output_boundary": "softmax output carried to Block4 ell/s=30/13",
    },
    {
        "he_config": "he2/block4",
        "steps": "step4",
        "poly_N": 32768,
        "slots": 16384,
        "coeff_modulus_bits": "[60,60,60,60,60,60,60]",
        "input_scale": 43,
        "weight_scale": 43,
        "mask_scale": 43,
        "bias_scale": 43,
        "output_boundary": "LN1 part1 x/sigma ell/s=30/13",
    },
    {
        "he_config": "he3/block5+block1 bridge",
        "steps": "step6,step8",
        "poly_N": 32768,
        "slots": 16384,
        "coeff_modulus_bits": "[60,60,60,60,56,38,40,60]",
        "input_scale": 46,
        "weight_scale": 46,
        "mask_scale": 46,
        "bias_scale": 46,
        "output_boundary": "GeLU/FFN2 bridge; logical rescale drop order 40,38,56,60,60,60",
    },
    {
        "he_config": "he4/block1",
        "steps": "step8",
        "poly_N": 16384,
        "slots": 8192,
        "coeff_modulus_bits": "[60,60,60,60,60]",
        "input_scale": 38,
        "weight_scale": 38,
        "mask_scale": 38,
        "bias_scale": 38,
        "output_boundary": "safe N=16384 full-slot FFN2 bridge; centered LN boundary ell/s=30/13",
    },
]


def he_configs_for_log(log_path: pathlib.Path) -> list[dict]:
    """Emit the HE configuration that was actually selected by this run."""
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    strict = detect_strict_graphs(log_path)
    rows = [dict(r) for r in HE_CONFIGS]

    if strict.get("block2"):
        rows[0].update({
            "poly_N": 16384,
            "slots": 8192,
            "coeff_modulus_bits": "[60,49,52,51,60]",
            "input_scale": 31,
            "weight_scale": 22,
            "mask_scale": 15,
            "bias_scale": 31,
            "output_boundary": "QK ell/s=20/11; packed V/residual ell/s=30/13; small-N MHP layout",
        })
    if strict.get("block3"):
        rows[1].update({
            "coeff_modulus_bits": "[60,31,31,31,31,31,55,60]",
            "input_scale": 28,
            "weight_scale": 31,
            "mask_scale": 31,
            "bias_scale": 31,
            "output_boundary": "HE exp n=6 strict scale plan; softmax output ell/s=30/13",
        })
    if strict.get("block4"):
        rows[2].update({
            "poly_N": 16384,
            "slots": 8192,
            "coeff_modulus_bits": "[60,54,56,57,60]",
            "input_scale": 35,
            "weight_scale": 22,
            "mask_scale": 14,
            "bias_scale": 67,
            "output_boundary": "V=24 Block4 graph; softmax*V 88->31; AttnOut/residual scale=67; LN1 boundary ell/s=30/13",
        })
    if strict.get("block5"):
        rows[3].update({
            "coeff_modulus_bits": "[60,51,31,42,31,60]",
            "input_scale": 31,
            "weight_scale": 22,
            "mask_scale": 31,
            "bias_scale": 20,
            "output_boundary": "optimized Block5 graph; GeLU branches CKKS->MPC bit_out=30",
        })

    if ("converting saved Block4 residual MPC share -> CKKS at scale=2^60" in text or
            "skip_square_rescale=1 -> rescale -> sigma=2^40" in text):
        rows[4].update({
            "coeff_modulus_bits": "[60,60,40,60]",
            "input_scale": 40,
            "weight_scale": 20,
            "mask_scale": 20,
            "bias_scale": 60,
            "output_boundary": "Block1 chain40: FFN2/residual scale=60; mean/centered/variance scale=40; CKKS->MPC local single-prime handoff then ell/s=30/13",
        })
    elif "converting saved Block4 residual MPC share -> CKKS at scale=2^52" in text:
        rows[4].update({
            "coeff_modulus_bits": "[60,60,60,60,60]",
            "input_scale": 38,
            "weight_scale": 38,
            "mask_scale": 38,
            "bias_scale": 52,
            "output_boundary": "safe full-slot N=16384 FFN2 bridge: FFN2 scale=76, mean scale=54, centered scale=54, CKKS->MPC ell/s=30/13",
        })
    elif "converting saved Block4 residual MPC share -> CKKS at scale=2^50" in text:
        rows[4].update({
            "coeff_modulus_bits": "[60,54,36,60]",
            "input_scale": 30,
            "weight_scale": 20,
            "mask_scale": 20,
            "bias_scale": 50,
            "output_boundary": "experimental short Block1 graph; faster but not the current correctness default",
        })
    return rows


def load_values(path: pathlib.Path) -> tuple[np.ndarray, dict]:
    meta = {}
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "tag=" in line and "size=" in line:
                    parts = line[1:].split()
                    for part in parts:
                        if "=" in part:
                            k, v = part.split("=", 1)
                            meta[k] = v
                else:
                    try:
                        meta.update(json.loads(line[1:].strip()))
                    except Exception:
                        pass
                continue
            vals.append(float(line))
    return np.asarray(vals, dtype=np.float64), meta


def file_stage(name: str) -> tuple[int, str]:
    m = re.match(r"L(\d+)_(step\d+)_OUT_", name)
    if m:
        return int(m.group(1)), m.group(2)
    m = re.match(r"head_(step\d+)_OUT_", name)
    if m:
        return 12, "head_" + m.group(1)
    if name == "final_logits_alice.txt":
        return 13, "logits"
    return 99, "unknown"


def stats_for(sec: np.ndarray, plain: np.ndarray) -> dict:
    n = min(sec.size, plain.size)
    sec = sec[:n]
    plain = plain[:n]
    diff = sec - plain
    ad = np.abs(diff)
    plain_abs = np.abs(plain)
    rmse = math.sqrt(float(np.mean(diff * diff))) if n else float("nan")
    plain_rms = math.sqrt(float(np.mean(plain * plain))) if n else float("nan")
    plain_mean_abs = float(np.mean(plain_abs)) if n else float("nan")
    plain_abs_max = float(np.max(plain_abs)) if n else float("nan")
    mean_abs = float(np.mean(ad)) if n else float("nan")
    if n > 1 and np.std(sec) > 0 and np.std(plain) > 0:
        corr = float(np.corrcoef(sec, plain)[0, 1])
    else:
        corr = float("nan")
    return {
        "count": n,
        "max_abs": float(np.max(ad)) if n else float("nan"),
        "mean_abs": mean_abs,
        "rmse": rmse,
        "p50_abs": float(np.percentile(ad, 50)) if n else float("nan"),
        "p95_abs": float(np.percentile(ad, 95)) if n else float("nan"),
        "p99_abs": float(np.percentile(ad, 99)) if n else float("nan"),
        "corr": corr,
        "secure_abs_max": float(np.max(np.abs(sec))) if n else float("nan"),
        "plain_abs_max": plain_abs_max,
        "plain_mean_abs": plain_mean_abs,
        "plain_rms": plain_rms,
        "rel_mean_abs_to_plain_mean_abs": (
            mean_abs / plain_mean_abs if plain_mean_abs > 0 else float("nan")
        ),
        "rel_rmse_to_plain_rms": (
            rmse / plain_rms if plain_rms > 0 else float("nan")
        ),
        "rel_max_abs_to_plain_abs_max": (
            float(np.max(ad)) / plain_abs_max if plain_abs_max > 0 else float("nan")
        ),
        "secure_mean": float(np.mean(sec)) if n else float("nan"),
        "plain_mean": float(np.mean(plain)) if n else float("nan"),
    }


def compare_projection_for(name: str, sec: np.ndarray,
                           plain: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Canonicalize debug-only packed tensors before comparing.

    Some dumps keep a historical filename ending in ``CLS_row`` even when the
    file contains the full [seq, hidden] tensor.  The pooler consumes only the
    CLS row, so compare that row for the head-step semantic signal.

    ``OUT_packed_V`` is a Block2->Block4 handoff boundary.  The plaintext
    reference is dumped in the original full-slot pair layout, while optimized
    small-N HE may return the same semantic V tensor in a split column-block
    layout.  Compare both after unpacking to [head, token, head_dim] so reports
    do not mistake a legal packing change for numerical error.
    """
    meta: dict[str, str] = {}
    if name == "head_step1_OUT_h12__post_final_LN__CLS_row.txt":
        hidden = 768
        n = min(sec.size, plain.size)
        if n >= hidden:
            meta["compare_projection"] = "head_cls_row"
            meta["compare_projection_kept"] = hidden
            meta["compare_projection_total"] = int(n)
            return sec[:hidden], plain[:hidden], meta

    if name.endswith("OUT_packed_V.txt"):
        n = min(sec.size, plain.size)
        sec = sec[:n]
        plain = plain[:n]
        heads, seq_len, head_dim = 12, 128, 64
        full_slot = 16384
        small_slot = 8192

        def full_pair_to_semantic(arr: np.ndarray) -> np.ndarray:
            out = np.zeros((heads, seq_len, head_dim), dtype=np.float64)
            half = full_slot // 2
            for h in range(heads):
                pair, side = divmod(h, 2)
                base = pair * full_slot + side * half
                for d in range(head_dim):
                    out[h, :, d] = arr[base + d * seq_len: base + (d + 1) * seq_len]
            return out.reshape(-1)

        def small_colblock_to_semantic(arr: np.ndarray) -> np.ndarray:
            out = np.zeros((heads, seq_len, head_dim), dtype=np.float64)
            half = small_slot // 2
            cols_per_half = half // seq_len
            col_blocks = (head_dim + cols_per_half - 1) // cols_per_half
            for h in range(heads):
                pair, side = divmod(h, 2)
                for d in range(head_dim):
                    col_block, local_col = divmod(d, cols_per_half)
                    base = (pair * col_blocks + col_block) * small_slot
                    base += side * half + local_col * seq_len
                    out[h, :, d] = arr[base: base + seq_len]
            return out.reshape(-1)

        plain_sem = full_pair_to_semantic(plain)
        candidates = [("packed_V_full_pair", full_pair_to_semantic(sec))]
        if sec.size == heads // 2 * 2 * small_slot:
            candidates.append(("packed_V_small_colblock",
                               small_colblock_to_semantic(sec)))

        best_name, best_sec = min(
            candidates,
            key=lambda item: float(np.sqrt(np.mean((item[1] - plain_sem) ** 2))),
        )
        meta["compare_projection"] = best_name
        meta["compare_projection_kept"] = int(best_sec.size)
        meta["compare_projection_total"] = int(n)
        return best_sec, plain_sem, meta
    return sec, plain, meta


def parse_times(log_path: pathlib.Path) -> list[dict]:
    rows = []
    if not log_path.exists():
        return rows
    pat = re.compile(r"\[layer (\d+)\] (step\d+) (.*?) ([0-9.]+)s")
    head_pat = re.compile(r"> head wall time: ([0-9.]+)s")
    with log_path.open(errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if m:
                rows.append({
                    "layer": int(m.group(1)),
                    "step": m.group(2),
                    "name": m.group(3).strip(),
                    "time_s": float(m.group(4)),
                })
            m = head_pat.search(line)
            if m:
                rows.append({"layer": 12, "step": "head", "name": "pooler/classifier head", "time_s": float(m.group(1))})
    return rows


def parse_ops(log_path: pathlib.Path) -> list[dict]:
    rows = []
    if not log_path.exists():
        return rows
    cur_layer = None
    with log_path.open(errors="ignore") as f:
        for line in f:
            m_layer = re.search(r"===== Bert_ckks layer (\d+) : begin", line)
            if m_layer:
                cur_layer = int(m_layer.group(1))
            if "[BLB MHP-ALL matmulcc]" in line:
                vals = dict(re.findall(r"(num_[A-Za-z0-9_]+)=([0-9]+)", line))
                if not vals:
                    continue
                vals["time_s"] = re.search(r"time=([0-9.]+)s", line).group(1) if re.search(r"time=([0-9.]+)s", line) else ""
                rows.append({"layer": cur_layer, "step": "step2", "component": "QK matmulcc", **vals})
            if "[BLB block4 softmax_v_mhp_all]" in line:
                vals = dict(re.findall(r"(num_[A-Za-z0-9_]+)=([0-9]+)", line))
                if not vals:
                    continue
                vals["time_s"] = re.search(r"time=([0-9.]+)s", line).group(1) if re.search(r"time=([0-9.]+)s", line) else ""
                rows.append({"layer": cur_layer, "step": "step4", "component": "softmax*V matmulcc", **vals})
            if "[BLB block4 diag->col]" in line:
                vals = dict(re.findall(r"(num_[A-Za-z0-9_]+)=([0-9]+)", line))
                if not vals:
                    continue
                rows.append({"layer": cur_layer, "step": "step4", "component": "diag-to-column repack", **vals})
            if "[BLB block4 Wo BSGS]" in line and "num_" in line:
                vals = dict(re.findall(r"(num_[A-Za-z0-9_]+)=([0-9]+)", line))
                if not vals:
                    continue
                vals["time_s"] = re.search(r"time=([0-9.]+)s", line).group(1) if re.search(r"time=([0-9.]+)s", line) else ""
                rows.append({"layer": cur_layer, "step": "step4", "component": "Wo BSGS ct-pt", **vals})
    return rows


def write_csv(path: pathlib.Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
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


def is_propagated_row(row: dict) -> bool:
    """Rows that are actual forward values, not duplicate/internal probes."""
    if row.get("status") != "ok":
        return False
    name = str(row.get("name", ""))
    if name == "final_logits_alice.txt" or name.startswith("head_"):
        return True
    if "gelu_poly_flat" in name or "gelu_poly_neg_flat" in name:
        return False
    if "MPC_recomputed" in name or "centered" in name:
        return False
    # Keep only values that form the forward boundary of each step.  The
    # qkv[0]/Q-row dump is useful for diagnosing Block2 internals, but it is a
    # single-layout probe and should not define propagated step2 correctness.
    keep_suffixes = (
        "OUT_sigma_inv__or_sigma_.txt",
        "OUT_x_flat_avg.txt",
        "OUT_LNpart2_residual.txt",
        "OUT_packed_V.txt",
        "OUT_softmax_qk_.txt",
        "OUT_sigma_flat.txt",
        "OUT_ffn_residual.txt",
        "OUT_ffn_residual_right_LN_part2.txt",
        "OUT_x_array.txt",
        "OUT_post_gelu.txt",
    )
    return name.endswith(keep_suffixes)


def aggregate_error_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[int, str], list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        groups.setdefault((int(r["layer"]), str(r["step"])), []).append(r)

    out = []
    for (layer, step), rs in sorted(groups.items()):
        count = sum(int(r.get("count", 0)) for r in rs)
        if count:
            mean_abs = sum(float(r["mean_abs"]) * int(r["count"]) for r in rs) / count
            rmse = math.sqrt(
                sum((float(r["rmse"]) ** 2) * int(r["count"]) for r in rs) / count
            )
            plain_mean_abs = (
                sum(float(r.get("plain_mean_abs", "nan")) * int(r["count"]) for r in rs)
                / count
                if all("plain_mean_abs" in r and str(r["plain_mean_abs"]) for r in rs)
                else float("nan")
            )
            plain_rms = (
                math.sqrt(
                    sum((float(r.get("plain_rms", "nan")) ** 2) * int(r["count"]) for r in rs)
                    / count
                )
                if all("plain_rms" in r and str(r["plain_rms"]) for r in rs)
                else float("nan")
            )
        else:
            mean_abs = float("nan")
            rmse = float("nan")
            plain_mean_abs = float("nan")
            plain_rms = float("nan")
        worst = max(rs, key=lambda r: float(r["max_abs"]))
        domain, operation = STEP_META.get(step, ("unknown", "unknown"))
        out.append({
            "layer": layer,
            "step": step,
            "compute_domain": domain,
            "operation": operation,
            "num_items": len(rs),
            "count": count,
            "max_abs": float(worst["max_abs"]),
            "worst_name": worst["name"],
            "mean_abs_weighted": mean_abs,
            "rmse_weighted": rmse,
            "plain_mean_abs_weighted": plain_mean_abs,
            "rel_mean_abs_to_plain_mean_abs": (
                mean_abs / plain_mean_abs if plain_mean_abs > 0 else float("nan")
            ),
            "plain_rms_weighted": plain_rms,
            "rel_rmse_to_plain_rms": (
                rmse / plain_rms if plain_rms > 0 else float("nan")
            ),
            "max_p95_abs": max(float(r["p95_abs"]) for r in rs),
            "min_corr": min(
                float(r["corr"]) for r in rs
                if not math.isnan(float(r["corr"]))
            ) if any(not math.isnan(float(r["corr"])) for r in rs) else float("nan"),
        })
    return out


def aggregate_error_by_step(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        groups.setdefault(str(r["step"]), []).append(r)
    out = []
    for step, rs in sorted(groups.items()):
        count = sum(int(r.get("count", 0)) for r in rs)
        if count:
            mean_abs = sum(float(r["mean_abs"]) * int(r["count"]) for r in rs) / count
            rmse = math.sqrt(
                sum((float(r["rmse"]) ** 2) * int(r["count"]) for r in rs) / count
            )
            plain_mean_abs = (
                sum(float(r.get("plain_mean_abs", "nan")) * int(r["count"]) for r in rs)
                / count
                if all("plain_mean_abs" in r and str(r["plain_mean_abs"]) for r in rs)
                else float("nan")
            )
            plain_rms = (
                math.sqrt(
                    sum((float(r.get("plain_rms", "nan")) ** 2) * int(r["count"]) for r in rs)
                    / count
                )
                if all("plain_rms" in r and str(r["plain_rms"]) for r in rs)
                else float("nan")
            )
        else:
            mean_abs = float("nan")
            rmse = float("nan")
            plain_mean_abs = float("nan")
            plain_rms = float("nan")
        worst = max(rs, key=lambda r: float(r["max_abs"]))
        domain, operation = STEP_META.get(step, ("unknown", "unknown"))
        out.append({
            "step": step,
            "compute_domain": domain,
            "operation": operation,
            "num_items": len(rs),
            "count": count,
            "max_abs": float(worst["max_abs"]),
            "worst_layer": worst["layer"],
            "worst_name": worst["name"],
            "mean_abs_weighted": mean_abs,
            "rmse_weighted": rmse,
            "plain_mean_abs_weighted": plain_mean_abs,
            "rel_mean_abs_to_plain_mean_abs": (
                mean_abs / plain_mean_abs if plain_mean_abs > 0 else float("nan")
            ),
            "plain_rms_weighted": plain_rms,
            "rel_rmse_to_plain_rms": (
                rmse / plain_rms if plain_rms > 0 else float("nan")
            ),
            "max_p95_abs": max(float(r["p95_abs"]) for r in rs),
        })
    return out


def timing_summary(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r["step"]), []).append(r)
    out = []
    for step, rs in sorted(groups.items()):
        vals = [float(r["time_s"]) for r in rs]
        domain, operation = STEP_META.get(step, ("MPC head" if step == "head" else "unknown", ""))
        out.append({
            "step": step,
            "compute_domain": domain,
            "operation": operation or rs[0].get("name", ""),
            "num_observations": len(vals),
            "total_time_s": sum(vals),
            "avg_time_s": sum(vals) / len(vals),
            "min_time_s": min(vals),
            "max_time_s": max(vals),
        })
    return out


def detect_strict_graphs(log_path: pathlib.Path) -> dict[str, bool]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    return {
        "block1": "[BLB FFN2 bridge] using full-slot column-major BSGS for Block1 N=16384" in text,
        "block2": "[BLB Block2 strict graph] enabled=1" in text,
        "block3": "60 31 31 31 31 31 55 60" in text,
        "block4": "[BLB block4 softmax_v_mhp_all] scale chain [strict graph]" in text,
        "block5": "[BLB block5 scale plan] strict=1" in text,
    }


def detect_gelu_degrees(log_path: pathlib.Path) -> dict[int, int]:
    """Return the actual Block5 GeLU degree used by each encoder layer."""
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    degrees: dict[int, int] = {}

    m = re.search(r"\[BLB GELU APPROX\].*?gelu_schedule=([0-9,]+)", text)
    if m:
        for layer, raw_degree in enumerate(m.group(1).split(",")):
            try:
                degrees[layer] = int(raw_degree)
            except ValueError:
                pass

    # Per-layer scale-plan lines are the ground truth when present.
    for layer, degree in re.findall(
        r"\[BLB block5 scale plan\].*?layer=(\d+).*?gelu_degree=(\d+)",
        text,
    ):
        degrees[int(layer)] = int(degree)
    return degrees


def observed_layers(timing_rows: list[dict], op_rows: list[dict]) -> list[int]:
    layers = set()
    for r in list(timing_rows) + list(op_rows):
        try:
            layer = int(r.get("layer"))
        except Exception:
            continue
        if 0 <= layer < 12:
            layers.add(layer)
    return sorted(layers) or [0]


def estimated_he_ops_per_layer(
    layers: list[int],
    strict: dict[str, bool],
    gelu_degrees: dict[int, int] | None = None,
) -> list[dict]:
    """Heavyweight HE op counts not all printed by the C++ logs.

    These are deterministic for the current BERT-base-shaped MRPC run:
    sequence L=128, hidden=768, intermediate=3072. Counts cover rotations,
    ct-pt, ct-ct and rescale-heavy operations. Additions, mod-switch metadata
    moves, and plaintext encodes are intentionally not counted as heavyweight
    HE ops.
    """
    rows = []
    gelu_degrees = gelu_degrees or {}
    for layer in layers:
        block2_qkv_rescale = 12 if strict.get("block2") else 864
        block1_ffn2_rescale = 0 if strict.get("block1") else 6
        block1_ln_rescale = 6 if strict.get("block1") else 13
        block3_exp_rescale = 72 if strict.get("block3") else 84
        gelu_degree = gelu_degrees.get(layer, 4)
        if strict.get("block5") and gelu_degree == 1:
            gelu_row = {
                "layer": layer,
                "step": "step6",
                "component": "GeLU degree-1 exact two-branch polynomial",
                "source": "static_count_from_code_degree_aware",
                "num_rot": 0,
                "num_ct_pt": 48,
                "num_ct_ct": 0,
                "num_rescale": 48,
                "notes": (
                    "strict layerwise graph: 24 FFN1 cts, positive/negative "
                    "linear branches each do one ct-pt multiply and rescale"
                ),
            }
        else:
            block5_gelu_rescale = 72 if strict.get("block5") else 264
            gelu_row = {
                "layer": layer,
                "step": "step6",
                "component": f"GeLU degree-{gelu_degree} two-branch polynomial",
                "source": (
                    "static_count_from_code_degree_aware"
                    if gelu_degree != 4
                    else "static_count_from_code"
                ),
                "num_rot": 0,
                "num_ct_pt": 192,
                "num_ct_ct": 72,
                "num_rescale": block5_gelu_rescale,
                "notes": (
                    "strict graph: x2/x3/x4 power chain plus final GeLU branch level-drops"
                    if strict.get("block5")
                    else "legacy: x2/x3/x4 plus pos/neg coefficient branches"
                ),
            }
        rows += [
            {
                "layer": layer,
                "step": "step2",
                "component": "Q/K/V ct-pt BSGS",
                "source": "static_count_from_code",
                "num_rot": 216,
                "num_ct_pt": 13824,
                "num_ct_ct": 0,
                "num_rescale": block2_qkv_rescale,
                "notes": (
                    "strict graph: Q/K mask2 alignment level-drop only"
                    if strict.get("block2")
                    else "legacy: per-output ct-pt BSGS rescale estimate"
                ),
            },
            {
                "layer": layer,
                "step": "step3",
                "component": "Softmax HE exp degree-2^n chain",
                "source": "static_count_from_code",
                "num_rot": 0,
                "num_ct_pt": 12,
                "num_ct_ct": 72,
                "num_rescale": block3_exp_rescale,
                "notes": (
                    "strict graph: x/2^n scale is metadata-aligned; six square/rescale rounds over 12 cts"
                    if strict.get("block3")
                    else "legacy: x/2^n ct-pt rescale plus six square/rescale rounds over 12 cts"
                ),
            },
            {
                "layer": layer,
                "step": "step6",
                "component": "FFN1 column-major BSGS ct-pt",
                "source": "static_count_from_code",
                "num_rot": 258,
                "num_ct_pt": 18432,
                "num_ct_ct": 0,
                "num_rescale": 24,
                "notes": "input_cts=6,out_cts=24,baby=16,giant=8",
            },
            {
                "layer": layer,
                "step": "step6",
                **gelu_row,
            },
            {
                "layer": layer,
                "step": "step8",
                "component": "FFN2 column-major BSGS ct-pt",
                "source": "static_count_from_code",
                "num_rot": 402,
                "num_ct_pt": 18432,
                "num_ct_ct": 0,
                "num_rescale": block1_ffn2_rescale,
                "notes": (
                    "strict graph: FFN2 ct-pt uses short-chain scale alignment without per-output rescale estimate"
                    if strict.get("block1")
                    else "legacy: input_cts=24,out_cts=6,baby=16,giant=8"
                ),
            },
            {
                "layer": layer,
                "step": "step8",
                "component": "next Block1 LN_part1 mean/variance",
                "source": "static_count_from_code",
                "num_rot": 84,
                "num_ct_pt": 13,
                "num_ct_ct": 6,
                "num_rescale": block1_ln_rescale,
                "notes": (
                    "strict graph: compact next-LN part1 level-drop estimate"
                    if strict.get("block1")
                    else "legacy: mean rotations + centered square variance path"
                ),
            },
        ]
    return rows


def normalize_op_rows(
    rows: list[dict],
    timing_rows: list[dict],
    strict: dict[str, bool],
    gelu_degrees: dict[int, int] | None = None,
) -> list[dict]:
    out = []
    numeric = [
        "num_rot", "num_ct_pt", "num_ct_ct", "num_cmul_rescale_chain",
        "num_coeff_masks_no_rescale", "num_baby_rot", "num_giant_rot",
        "num_rescale",
    ]
    for r in list(rows) + estimated_he_ops_per_layer(
        observed_layers(timing_rows, rows),
        strict,
        gelu_degrees,
    ):
        rr = dict(r)
        rr.setdefault("source", "instrumented_log")
        for k in numeric:
            rr.setdefault(k, 0)
        out.append(rr)
    return out


def aggregate_ops(rows: list[dict]) -> list[dict]:
    numeric = [
        "num_rot", "num_ct_pt", "num_ct_ct", "num_cmul_rescale_chain",
        "num_coeff_masks_no_rescale", "num_baby_rot", "num_giant_rot",
        "num_rescale",
    ]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r["step"]), []).append(r)
    out = []
    for step, rs in sorted(groups.items()):
        domain, operation = STEP_META.get(step, ("unknown", "unknown"))
        row = {
            "step": step,
            "compute_domain": domain,
            "operation": operation,
            "num_components": len(rs),
        }
        for k in numeric:
            total = 0
            for r in rs:
                try:
                    total += int(r.get(k, 0) or 0)
                except ValueError:
                    pass
            row[k] = total
        out.append(row)
    return out


def logits_compare(secure_dir: pathlib.Path, plain_dir: pathlib.Path) -> list[dict]:
    sec_path = secure_dir / "final_logits_alice.txt"
    plain_path = plain_dir / "plain_logits.txt"
    if not sec_path.exists() or not plain_path.exists():
        return []
    sec, _ = load_values(sec_path)
    plain, _ = load_values(plain_path)
    n = min(sec.size, plain.size)
    if n == 0:
        return []
    def softmax(x: np.ndarray) -> np.ndarray:
        y = x - np.max(x)
        e = np.exp(y)
        return e / np.sum(e)
    ps = softmax(sec[:n])
    pp = softmax(plain[:n])
    rows = []
    for i in range(n):
        rows.append({
            "class": i,
            "secure_logit": float(sec[i]),
            "plain_logit": float(plain[i]),
            "logit_abs_error": float(abs(sec[i] - plain[i])),
            "secure_probability": float(ps[i]),
            "plain_probability": float(pp[i]),
            "probability_abs_error": float(abs(ps[i] - pp[i])),
        })
    return rows


def make_svg(path: pathlib.Path, rows: list[dict]) -> None:
    rows = [r for r in rows if r.get("status") == "ok"]
    rows.sort(key=lambda r: (int(r["layer"]), r["step"], r["name"]))
    if not rows:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>\n")
        return
    width = max(1000, 18 * len(rows) + 180)
    height = 520
    left, right, top, bottom = 90, 30, 30, 140
    plot_w = width - left - right
    plot_h = height - top - bottom
    vals = np.array([max(float(r["max_abs"]), 1e-12) for r in rows])
    logs = np.log10(vals)
    lo = min(-8.0, float(np.floor(logs.min())))
    hi = max(0.0, float(np.ceil(logs.max())))
    def y(v):
        lv = math.log10(max(v, 1e-12))
        return top + (hi - lv) / (hi - lo) * plot_h
    bar_w = max(4, plot_w / len(rows) * 0.72)
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
        "<style>text{font-family:Arial,Helvetica,sans-serif;font-size:12px} .tiny{font-size:10px}</style>",
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top+plot_h}' stroke='#222'/>",
        f"<line x1='{left}' y1='{top+plot_h}' x2='{left+plot_w}' y2='{top+plot_h}' stroke='#222'/>",
        f"<text x='{left}' y='18' font-size='16' font-weight='700'>Secure vs plaintext absolute error by step (max_abs, log10 scale)</text>",
    ]
    for tick in range(int(lo), int(hi) + 1):
        yy = y(10 ** tick)
        parts.append(f"<line x1='{left}' y1='{yy:.1f}' x2='{left+plot_w}' y2='{yy:.1f}' stroke='#ddd'/>")
        parts.append(f"<text x='8' y='{yy+4:.1f}'>1e{tick}</text>")
    colors = {
        "step1": "#70ad47", "step2": "#9dc3e6", "step3": "#f4b183", "step4": "#b4a7d6",
        "step5": "#70ad47", "step6": "#a9d18e", "step7": "#ffd966", "step8": "#c5e0b4",
        "head_step1": "#a6a6a6", "head_step3": "#a6a6a6", "head_step4": "#a6a6a6", "logits": "#c00000",
    }
    for i, r in enumerate(rows):
        x = left + (i + 0.5) * plot_w / len(rows)
        yy = y(float(r["max_abs"]))
        hh = top + plot_h - yy
        step = r["step"]
        parts.append(f"<rect x='{x-bar_w/2:.1f}' y='{yy:.1f}' width='{bar_w:.1f}' height='{hh:.1f}' fill='{colors.get(step, '#808080')}'/>")
        label = f"L{r['layer']} {step}" if int(r["layer"]) < 12 else step
        if i % max(1, len(rows)//60) == 0:
            parts.append(f"<text class='tiny' transform='translate({x:.1f},{height-bottom+15}) rotate(70)'>{label}</text>")
    worst = max(rows, key=lambda r: float(r["max_abs"]))
    parts.append(f"<text x='{left}' y='{height-35}' font-weight='700'>Worst: layer={worst['layer']} step={worst['step']} file={worst['name']} max_abs={float(worst['max_abs']):.6g}</text>")
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def md_table(rows: list[dict], columns: list[tuple[str, str]], limit: int | None = None) -> list[str]:
    if limit is not None:
        rows = rows[:limit]
    out = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for r in rows:
        vals = []
        for key, _ in columns:
            v = r.get(key, "")
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        out.append("| " + " | ".join(vals) + " |")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--secure_dir", required=True)
    p.add_argument("--plain_dir", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    secure_dir = pathlib.Path(args.secure_dir)
    plain_dir = pathlib.Path(args.plain_dir)
    run_dir = pathlib.Path(args.run_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    names = sorted({p.name for p in secure_dir.glob("*.txt")} | {p.name for p in plain_dir.glob("*.txt")})
    for name in names:
        if not (re.match(r"L\d+_step\d+_OUT_", name) or re.match(r"head_step\d+_OUT_", name) or name == "final_logits_alice.txt"):
            continue
        sec_name = name
        plain_name = "plain_logits.txt" if name == "final_logits_alice.txt" else name
        sec_path = secure_dir / sec_name
        plain_path = plain_dir / plain_name
        layer, step = file_stage(name)
        base = {
            "name": name,
            "layer": layer,
            "step": step,
            "compute_domain": STEP_META.get(step, ("unknown", ""))[0],
            "operation": STEP_META.get(step, ("", "unknown"))[1],
        }
        if not sec_path.exists() or not plain_path.exists():
            rows.append({**base, "status": "missing_secure" if not sec_path.exists() else "missing_plain"})
            continue
        sec, meta = load_values(sec_path)
        plain, _ = load_values(plain_path)
        if sec.size != plain.size:
            rows.append({**base, "status": "size_mismatch", "secure_count": sec.size, "plain_count": plain.size})
            continue
        sec_cmp, plain_cmp, projection_meta = compare_projection_for(
            name, sec, plain)
        rows.append({
            **base,
            "status": "ok",
            **meta,
            **projection_meta,
            **stats_for(sec_cmp, plain_cmp),
        })

    rows.sort(key=lambda r: (int(r.get("layer", 99)), r.get("step", ""), r.get("name", "")))
    write_csv(out_dir / "step_error_stats.csv", rows)
    with (out_dir / "step_error_stats.json").open("w") as f:
        json.dump(rows, f, indent=2)
    make_svg(out_dir / "error_propagation.svg", rows)
    propagated_rows = [r for r in rows if is_propagated_row(r)]
    agg_all = aggregate_error_rows(rows)
    agg_propagated = aggregate_error_rows(propagated_rows)
    by_step_all = aggregate_error_by_step(rows)
    by_step_propagated = aggregate_error_by_step(propagated_rows)
    write_csv(out_dir / "propagated_step_error_stats.csv", propagated_rows)
    make_svg(out_dir / "propagated_error_propagation.svg", propagated_rows)
    write_csv(out_dir / "step_error_aggregate_all.csv", agg_all)
    write_csv(out_dir / "step_error_aggregate_propagated.csv", agg_propagated)
    write_csv(out_dir / "step_error_by_step_all.csv", by_step_all)
    write_csv(out_dir / "step_error_by_step_propagated.csv", by_step_propagated)
    alice_log = run_dir / "alice.log"
    timing_rows = parse_times(alice_log)
    write_csv(out_dir / "step_timing.csv", timing_rows)
    timing_rows_summary = timing_summary(timing_rows)
    write_csv(out_dir / "step_timing_summary.csv", timing_rows_summary)
    parsed_op_rows = parse_ops(alice_log)
    op_rows = normalize_op_rows(
        parsed_op_rows,
        timing_rows,
        detect_strict_graphs(alice_log),
        detect_gelu_degrees(alice_log),
    )
    write_csv(out_dir / "operation_counts.csv", parsed_op_rows)
    write_csv(out_dir / "operation_counts_full.csv", op_rows)
    op_by_step = aggregate_ops(op_rows)
    write_csv(out_dir / "operation_counts_by_step.csv", op_by_step)
    write_csv(out_dir / "he_configs.csv", he_configs_for_log(alice_log))
    logits_rows = logits_compare(secure_dir, plain_dir)
    write_csv(out_dir / "final_logits_compare.csv", logits_rows)

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    worst_all = max(ok_rows, key=lambda r: float(r["max_abs"])) if ok_rows else None
    worst = max(propagated_rows, key=lambda r: float(r["max_abs"])) if propagated_rows else worst_all
    logits = [r for r in ok_rows if r.get("step") == "logits"]
    summary = {
        "secure_dir": str(secure_dir),
        "plain_dir": str(plain_dir),
        "run_dir": str(run_dir),
        "num_compared": len(ok_rows),
        "num_propagated_compared": len(propagated_rows),
        "num_rows_total": len(rows),
        "worst_propagated": worst,
        "worst_all_including_internal_probes": worst_all,
        "logits": logits[0] if logits else None,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    md = ["# Secure Step Error Report", ""]
    if worst:
        md.append(f"- Worst propagated max_abs: `{worst['max_abs']:.6g}` at `{worst['name']}` ({worst['operation']}).")
    if worst_all and worst_all is not worst:
        md.append(
            f"- Worst internal/debug probe max_abs: `{worst_all['max_abs']:.6g}` at "
            f"`{worst_all['name']}`. This is not used as the main correctness criterion."
        )
    if logits:
        l = logits[0]
        md.append(f"- Final logits max_abs: `{l['max_abs']:.6g}`, rmse: `{l['rmse']:.6g}`, corr: `{l['corr']:.6g}`.")
    if agg_propagated:
        mw = max(agg_propagated, key=lambda r: float(r["max_abs"]))
        md.append(
            f"- Worst propagated max_abs: `{mw['max_abs']:.6g}` at "
            f"`L{mw['layer']} {mw['step']}` (`{mw['worst_name']}`)."
        )
    md += ["", "## Final logits/probabilities", ""]
    md += md_table(logits_rows, [
        ("class", "class"),
        ("secure_logit", "secure_logit"),
        ("plain_logit", "plain_logit"),
        ("logit_abs_error", "logit_abs_error"),
        ("secure_probability", "secure_prob"),
        ("plain_probability", "plain_prob"),
        ("probability_abs_error", "prob_abs_error"),
    ])
    md += ["", "## Propagated error by step", ""]
    md += md_table(by_step_propagated, [
        ("step", "step"),
        ("compute_domain", "domain"),
        ("max_abs", "max_abs"),
        ("rmse_weighted", "rmse_weighted"),
        ("mean_abs_weighted", "mean_abs_weighted"),
        ("worst_layer", "worst_layer"),
        ("worst_name", "worst_name"),
    ])
    md += [
        "",
        "Note: `step_error_by_step_all.csv` also includes internal GeLU "
        "polynomial branches before MPC mux. Those branches can have large "
        "unselected values; `step_error_by_step_propagated.csv` filters to "
        "values that continue on the main forward path.",
        "",
        "## Timing summary",
        "",
    ]
    md += md_table(timing_rows_summary, [
        ("step", "step"),
        ("compute_domain", "domain"),
        ("avg_time_s", "avg_time_s"),
        ("total_time_s", "total_time_s"),
        ("min_time_s", "min_time_s"),
        ("max_time_s", "max_time_s"),
    ])
    md += ["", "## HE heavyweight op counts by step", ""]
    md += md_table(op_by_step, [
        ("step", "step"),
        ("compute_domain", "domain"),
        ("num_rot", "rot"),
        ("num_ct_pt", "ct_pt"),
        ("num_ct_ct", "ct_ct"),
        ("num_cmul_rescale_chain", "cmul_rescale_chain"),
        ("num_coeff_masks_no_rescale", "coeff_masks"),
        ("num_rescale", "rescale_est"),
    ])
    md += [
        "",
        "Generated files:",
        "- `step_error_stats.csv` / `.json`",
        "- `error_propagation.svg`",
        "- `propagated_step_error_stats.csv`",
        "- `propagated_error_propagation.svg`",
        "- `step_error_aggregate_all.csv`",
        "- `step_error_aggregate_propagated.csv`",
        "- `step_error_by_step_all.csv`",
        "- `step_error_by_step_propagated.csv`",
        "- `step_timing.csv`",
        "- `step_timing_summary.csv`",
        "- `operation_counts.csv`",
        "- `operation_counts_full.csv`",
        "- `operation_counts_by_step.csv`",
        "- `he_configs.csv`",
        "- `final_logits_compare.csv`",
    ]
    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
