#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path


ROOT = Path("/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt")
OUTROOT = ROOT / "perf_reports/layer2_he_legacy_opt_20260522_2130"
REPORT_DIR = OUTROOT / "report"
RUNS = {
    "legacy": OUTROOT / "legacy_id407_p21120",
    "optimized": OUTROOT / "optimized_id407_p21320",
}
LAYER = 2


STEP_TO_BLOCK = {
    8: "Block1",
    2: "Block2",
    3: "Block3",
    4: "Block4",
    6: "Block5",
}


def f(x: float) -> str:
    if x is None or not math.isfinite(x):
        return "-"
    return f"{x:.3f}"


def pct(old: float, new: float) -> float:
    if old == 0 or not math.isfinite(old) or not math.isfinite(new):
        return float("nan")
    return (old - new) / old * 100.0


def read_text(path: Path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def parse_elapsed(s: str) -> float:
    parts = s.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return float("nan")


def parse_time_err(path: Path) -> dict:
    out = {}
    txt = read_text(path)
    for line in txt.splitlines():
        if "Maximum resident set size" in line:
            out["max_rss_kb"] = float(line.rsplit(":", 1)[1].strip())
        elif "Elapsed (wall clock) time" in line:
            out["elapsed_s"] = parse_elapsed(line.split("):", 1)[1].strip())
        elif "Percent of CPU" in line:
            m = re.search(r"([0-9.]+)%", line)
            if m:
                out["cpu_percent"] = float(m.group(1))
        elif "User time" in line:
            out["user_s"] = float(line.rsplit(":", 1)[1].strip())
        elif "System time" in line:
            out["sys_s"] = float(line.rsplit(":", 1)[1].strip())
    return out


def parse_run(run: Path) -> dict:
    log = read_text(run / "alice.log")
    data = {
        "steps": {},
        "phase": {},
        "block3_phase": {},
        "ops": {},
        "comm_bytes": float("nan"),
        "rounds": float("nan"),
        "alice": parse_time_err(run / "alice.err"),
        "bob": parse_time_err(run / "bob.err"),
        "correctness": {},
    }

    step_re = re.compile(rf"^\[layer {LAYER}\] step(\d+) .*? ([0-9.eE+-]+)s$")
    phase_re = re.compile(
        rf"^\[BLB (STEP2|BLOCK4|BLOCK5|BLOCK1) TIMER\] party=1 layer={LAYER} "
        r"phase=([^ ]+) seconds=([0-9.eE+-]+)"
    )
    b3_re = re.compile(r"^\[BLB BLOCK3 TIMER\] party=1 phase=([^ ]+) seconds=([0-9.eE+-]+)")
    post_re = re.compile(r"^> post-loop n_comm=([0-9.eE+-]+) n_rounds=([0-9.eE+-]+)")

    b3_all: dict[str, list[float]] = {}
    for line in log.splitlines():
        m = step_re.match(line)
        if m:
            data["steps"][int(m.group(1))] = float(m.group(2))
            continue
        m = phase_re.match(line)
        if m:
            data["phase"][m.group(2)] = float(m.group(3))
            continue
        m = b3_re.match(line)
        if m:
            b3_all.setdefault(m.group(1), []).append(float(m.group(2)))
            continue
        m = post_re.match(line)
        if m:
            data["comm_bytes"] = float(m.group(1))
            data["rounds"] = float(m.group(2))
            continue

        if "[BLB MHP-ALL matmulcc]" in line:
            data["ops"]["Block2 QK"] = kv_ops(line)
        elif "[BLB block4 softmax_v_mhp_all]" in line and "num_rot=" in line:
            data["ops"]["Block4 softmax*V"] = kv_ops(line)
        elif "[BLB block4 diag->col]" in line and "num_rot=" in line:
            data["ops"]["Block4 diag->col"] = kv_ops(line)
        elif "[BLB block4 Wo BSGS]" in line and "num_rot=" in line:
            data["ops"]["Block4 Wo"] = kv_ops(line)

    data["block3_phase"] = {k: v[-1] for k, v in b3_all.items() if v}

    # correctness rows
    cpath = run / "compare/step_error_stats.csv"
    if cpath.exists():
        with cpath.open(newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("status") == "ok" and row["name"].startswith("L2_step8_OUT_"):
                    data["correctness"][row["name"]] = row
    return data


def kv_ops(line: str) -> dict:
    out = {}
    for k, v in re.findall(r"(num_[A-Za-z0-9_]+|time|offline_plain_encode)=([0-9.eE+-]+)", line):
        out[k] = float(v)
    return out


def block_rows(parsed: dict[str, dict]) -> list[dict]:
    rows = []
    for name, d in parsed.items():
        p = d["phase"]
        b3 = d["block3_phase"]
        steps = d["steps"]
        configs = {
            "Block1": {
                "observed": steps.get(8, float("nan")),
                "offline": p.get("alice_inline_ffn2_weight_plain_encode_offline_reusable", 0.0)
                + p.get("alice_inline_ffn2_bias_plain_encode_offline_reusable", 0.0),
                "mpc_to_he": p.get("mpc_to_ckks_gelu_output", 0.0)
                + p.get("mpc_to_ckks_ffn2_residual", 0.0),
                "he_core": p.get("alice_he_ffn2_ctpt_core", 0.0)
                + p.get("alice_he_ffn2_residual_add", 0.0)
                + p.get("alice_he_next_layer_block1_ln_part1", 0.0),
                "he_to_mpc": p.get("ckks_to_mpc_block1_outputs", 0.0),
            },
            "Block2": {
                "observed": steps.get(2, float("nan")),
                "offline": p.get("alice_stream_preprocess_pp1", 0.0),
                "mpc_to_he": p.get("mpc_to_ckks_x_sigma", 0.0),
                "he_core": p.get("alice_ln2_he_chain_x_sigma_gamma_beta", 0.0)
                + p.get("alice_linear1_qkv_and_qk", 0.0),
                "he_to_mpc": p.get("ckks_to_mpc_block2_outputs", 0.0),
            },
            "Block3": {
                "observed": steps.get(3, float("nan")),
                "offline": 0.0,
                "mpc_to_he": b3.get("he_exp_mpc_to_ckks_input", 0.0),
                "he_core": b3.get("he_exp_alice_he_power_exp_chain", 0.0),
                "he_to_mpc": b3.get("he_exp_ckks_to_mpc_output", 0.0),
            },
            "Block4": {
                "observed": steps.get(4, float("nan")),
                "offline": p.get("alice_stream_preprocess_pp2_offline_reusable", 0.0),
                "mpc_to_he": p.get("mpc_to_ckks_softmax_v_residual", 0.0),
                "he_core": p.get("alice_he_softmax_v", 0.0)
                + p.get("alice_he_softmax_v_to_wo_layout", 0.0)
                + p.get("alice_he_wo_ctpt", 0.0)
                + p.get("alice_he_residual_and_ln_part1", 0.0),
                "he_to_mpc": p.get("ckks_to_mpc_block4_outputs", 0.0),
            },
            "Block5": {
                "observed": steps.get(6, 0.0) + steps.get(7, 0.0),
                "offline": p.get("alice_ln_plain_encode_offline_reusable", 0.0),
                "mpc_to_he": p.get("mpc_to_ckks_ln1_part2_inputs", 0.0),
                "he_core": p.get("alice_he_ln1_part2_core", 0.0)
                + p.get("alice_he_ffn1_core_including_plain_encode", 0.0)
                + p.get("alice_he_gelu_poly_core_including_plain_encode", 0.0),
                "he_to_mpc": p.get("ckks_to_mpc_block5_outputs", 0.0),
            },
        }
        for block, vals in configs.items():
            observed = vals["observed"]
            online = observed - vals["offline"]
            mpc_misc = online - vals["mpc_to_he"] - vals["he_core"] - vals["he_to_mpc"]
            rows.append({
                "variant": name,
                "block": block,
                "observed_s": observed,
                "offline_reusable_s": vals["offline"],
                "online_excl_offline_s": online,
                "mpc_to_he_s": vals["mpc_to_he"],
                "he_core_online_s": vals["he_core"],
                "he_to_mpc_s": vals["he_to_mpc"],
                "mpc_misc_s": mpc_misc,
            })
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    parsed = {k: parse_run(v) for k, v in RUNS.items()}
    rows = block_rows(parsed)
    write_csv(REPORT_DIR / "layer2_block_breakdown.csv", rows, [
        "variant", "block", "observed_s", "offline_reusable_s",
        "online_excl_offline_s", "mpc_to_he_s", "he_core_online_s",
        "he_to_mpc_s", "mpc_misc_s",
    ])

    by_block = {(r["variant"], r["block"]): r for r in rows}
    cmp_rows = []
    for block in ["Block1", "Block2", "Block3", "Block4", "Block5"]:
        l = by_block[("legacy", block)]
        o = by_block[("optimized", block)]
        cmp_rows.append({
            "block": block,
            "legacy_observed_s": l["observed_s"],
            "opt_observed_s": o["observed_s"],
            "observed_drop_pct": pct(l["observed_s"], o["observed_s"]),
            "legacy_he_core_s": l["he_core_online_s"],
            "opt_he_core_s": o["he_core_online_s"],
            "he_core_drop_pct": pct(l["he_core_online_s"], o["he_core_online_s"]),
            "legacy_mpc_to_he_s": l["mpc_to_he_s"],
            "opt_mpc_to_he_s": o["mpc_to_he_s"],
            "mpc_to_he_drop_pct": pct(l["mpc_to_he_s"], o["mpc_to_he_s"]),
            "legacy_he_to_mpc_s": l["he_to_mpc_s"],
            "opt_he_to_mpc_s": o["he_to_mpc_s"],
            "he_to_mpc_drop_pct": pct(l["he_to_mpc_s"], o["he_to_mpc_s"]),
        })
    write_csv(REPORT_DIR / "layer2_legacy_vs_optimized.csv", cmp_rows, list(cmp_rows[0].keys()))

    mem_rows = []
    for variant, d in parsed.items():
        alice = d["alice"]
        bob = d["bob"]
        mem_rows.append({
            "variant": variant,
            "alice_elapsed_s": alice.get("elapsed_s", float("nan")),
            "bob_elapsed_s": bob.get("elapsed_s", float("nan")),
            "alice_cpu_pct": alice.get("cpu_percent", float("nan")),
            "bob_cpu_pct": bob.get("cpu_percent", float("nan")),
            "alice_max_rss_gb": alice.get("max_rss_kb", 0.0) / 1e6,
            "bob_max_rss_gb": bob.get("max_rss_kb", 0.0) / 1e6,
            "sum_process_max_rss_gb": (alice.get("max_rss_kb", 0.0) + bob.get("max_rss_kb", 0.0)) / 1e6,
            "post_loop_comm_gb": d["comm_bytes"] / 1e9,
            "post_loop_rounds": d["rounds"],
        })
    write_csv(REPORT_DIR / "run_memory_comm.csv", mem_rows, list(mem_rows[0].keys()))

    # correctness
    corr_rows = []
    for variant, d in parsed.items():
        for fname, row in d["correctness"].items():
            corr_rows.append({
                "variant": variant,
                "name": fname,
                "count": row["count"],
                "mean_abs": row["mean_abs"],
                "rmse": row["rmse"],
                "max_abs": row["max_abs"],
                "corr": row["corr"],
                "rel_mean_abs_to_plain_mean_abs": row["rel_mean_abs_to_plain_mean_abs"],
                "secure_abs_max": row["secure_abs_max"],
                "plain_abs_max": row["plain_abs_max"],
            })
    write_csv(REPORT_DIR / "correctness_layer2.csv", corr_rows, [
        "variant", "name", "count", "mean_abs", "rmse", "max_abs", "corr",
        "rel_mean_abs_to_plain_mean_abs", "secure_abs_max", "plain_abs_max",
    ])

    # operation counts
    op_rows = []
    for variant, d in parsed.items():
        for comp, vals in d["ops"].items():
            op_rows.append({"variant": variant, "component": comp, **vals})
    if op_rows:
        fields = sorted({k for r in op_rows for k in r.keys()})
        write_csv(REPORT_DIR / "operation_counts_layer2.csv", op_rows, fields)

    label = (Path("/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt/labels.txt")
             .read_text().splitlines()[407].strip())
    pred_line = (Path("/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt/preds.txt")
                 .read_text().splitlines()[407].strip())
    plain_logits = ", ".join((OUTROOT / "plain_id407/plain_logits.txt").read_text().split()) if (OUTROOT / "plain_id407/plain_logits.txt").exists() else ""

    report = []
    report.append("# Layer2 HE 图结构优化 A/B 报告\n")
    report.append("实验对象：真实权重、真实输入 `id=407`，运行 `BLB_CKKS_NUM_LAYERS=3`，取 layer2 完整层输出做正确性比较。注意：本实验没有跑 12 层分类头，因此 secure 端没有最终 logits；true label 和 plaintext full-model logits 只作为数据样本参考。\n")
    report.append("线程配置：`OMP_NUM_THREADS=32`，HE core 相关线程上限 32，`nt=8`，`BLB_MPC_THREADS=8`，`BLB_CONVERSION_THREADS=8`，Block2 QK product 8 线程，Block4/5/1 的 BSGS 子阶段启用 32 线程。\n")
    report.append("## 总览\n")
    m = {r["variant"]: r for r in mem_rows}
    l, o = m["legacy"], m["optimized"]
    report.append(md_table([
        ["3-layer wall(Alice)", f(l["alice_elapsed_s"]), f(o["alice_elapsed_s"]), f(pct(l["alice_elapsed_s"], o["alice_elapsed_s"])) + "%"],
        ["post-loop 通信量", f(l["post_loop_comm_gb"]) + "GB", f(o["post_loop_comm_gb"]) + "GB", f(pct(l["post_loop_comm_gb"], o["post_loop_comm_gb"])) + "%"],
        ["post-loop 轮次", f(l["post_loop_rounds"]), f(o["post_loop_rounds"]), f(pct(l["post_loop_rounds"], o["post_loop_rounds"])) + "%"],
        ["Alice peak RSS", f(l["alice_max_rss_gb"]) + "GB", f(o["alice_max_rss_gb"]) + "GB", f(pct(l["alice_max_rss_gb"], o["alice_max_rss_gb"])) + "%"],
        ["Bob peak RSS", f(l["bob_max_rss_gb"]) + "GB", f(o["bob_max_rss_gb"]) + "GB", f(pct(l["bob_max_rss_gb"], o["bob_max_rss_gb"])) + "%"],
        ["Alice CPU util", f(l["alice_cpu_pct"]) + "%", f(o["alice_cpu_pct"]) + "%", "-"],
    ], ["metric", "legacy", "optimized", "下降/变化"]))
    report.append("\n")

    report.append("## Layer2 按 Block 拆分\n")
    tbl = []
    for r in cmp_rows:
        tbl.append([
            r["block"],
            f(r["legacy_observed_s"]),
            f(r["opt_observed_s"]),
            f(r["observed_drop_pct"]) + "%",
            f(r["legacy_he_core_s"]),
            f(r["opt_he_core_s"]),
            f(r["he_core_drop_pct"]) + "%",
            f(r["legacy_mpc_to_he_s"]) + "/" + f(r["opt_mpc_to_he_s"]),
            f(r["legacy_he_to_mpc_s"]) + "/" + f(r["opt_he_to_mpc_s"]),
        ])
    report.append(md_table(tbl, ["block", "legacy obs", "opt obs", "obs drop", "legacy HE core", "opt HE core", "HE core drop", "MPC->HE L/O", "HE->MPC L/O"]))
    report.append("\n")

    legacy_he_total = sum(by_block[("legacy", b)]["he_core_online_s"] for b in ["Block1", "Block2", "Block3", "Block4", "Block5"])
    opt_he_total = sum(by_block[("optimized", b)]["he_core_online_s"] for b in ["Block1", "Block2", "Block3", "Block4", "Block5"])
    legacy_obs_total = sum(by_block[("legacy", b)]["observed_s"] for b in ["Block1", "Block2", "Block3", "Block4", "Block5"])
    opt_obs_total = sum(by_block[("optimized", b)]["observed_s"] for b in ["Block1", "Block2", "Block3", "Block4", "Block5"])
    report.append(f"Layer2 五个 HE block 合计：observed `{legacy_obs_total:.3f}s -> {opt_obs_total:.3f}s`，下降 `{pct(legacy_obs_total, opt_obs_total):.2f}%`；HE core online `{legacy_he_total:.3f}s -> {opt_he_total:.3f}s`，下降 `{pct(legacy_he_total, opt_he_total):.2f}%`。\n")

    report.append("## 正确性\n")
    report.append(f"- true label: `{label}`\n")
    report.append(f"- `preds.txt` full-model plaintext: `{pred_line}`\n")
    report.append(f"- trace plaintext logits: `{plain_logits}`\n")
    corr_tbl = []
    for r in corr_rows:
        corr_tbl.append([
            r["variant"], r["name"], r["count"], f(float(r["mean_abs"])),
            f(float(r["rmse"])), f(float(r["max_abs"])), f(float(r["corr"])),
            f(float(r["rel_mean_abs_to_plain_mean_abs"])),
        ])
    report.append(md_table(corr_tbl, ["variant", "tensor", "count", "mean abs", "rmse", "max abs", "corr", "mean abs/plain mean abs"]))
    report.append("\n")

    report.append("## 操作数与 HE core 解释\n")
    op_tbl = []
    for r in op_rows:
        op_tbl.append([
            r.get("variant", ""), r.get("component", ""),
            f(float(r.get("num_rot", 0.0))) if "num_rot" in r else "-",
            f(float(r.get("num_ct_ct", 0.0))) if "num_ct_ct" in r else "-",
            f(float(r.get("num_cmul_rescale_chain", 0.0))) if "num_cmul_rescale_chain" in r else "-",
            f(float(r.get("num_coeff_masks_no_rescale", 0.0))) if "num_coeff_masks_no_rescale" in r else "-",
            f(float(r.get("time", 0.0))) if "time" in r else "-",
        ])
    report.append(md_table(op_tbl, ["variant", "component", "rot", "ct-ct", "cmul+rescale", "mask no-rescale", "kernel time"]))
    report.append("\n")
    report.append("- Block1：FFN2 明密文矩阵乘 + FFN residual + 下一层 LayerNorm part1。图优化主要降低 FFN2/残差/输出转换附近的 scale 和模数链。\n")
    report.append("- Block2：LN part2 后的 QKV 明密文矩阵乘和 QK^T 密密矩阵乘。优化后 QK kernel 操作数不变，但低 level/短链让 HE core 从 legacy 明显下降；本次 Block2 总时间仍被 `mpc_to_ckks_x_sigma` 和可复用 `pp1` preprocess 影响。\n")
    report.append("- Block3：softmax 的 HE exp 链 + MPC sum/reciprocal/cmp/mux。此次结构变化小，所以 HE core 改善有限。\n")
    report.append("- Block4：softmax*V + Wo + residual + LN1 part1。优化后 `softmax*V` 的 `cmul+rescale` 从 520 降到 128，diag->col rescale 从 6 降到 0，HE core 明显下降；但 MPC->HE 转换仍是大头。\n")
    report.append("- Block5：LN1 part2 + FFN1 + GeLU polynomial，以及 step7 的 GeLU MPC mux 输出。优化后 GeLU poly HE core 大幅下降，但 HE->MPC 四类 payload 转换仍较重，通信量没有同步下降。\n")
    report.append("\n")

    report.append("## 为什么通信量没有随模数链下降\n")
    report.append("HE 模数链缩短直接降低的是 Alice 侧密文 RNS limbs、rotation/multiply/rescale 的单次成本和内存占用；但 `post-loop n_comm` 主要来自 MPC 非线性和 HE<->MPC 转换。当前 conversion 里的 ring/field 扩展、精确 truncation、OT/compare 仍按 share 数量、bitwidth、payload 个数主导。optimized 的 Block5 CKKS->MPC payload 甚至从 4.876GB 增到 5.286GB，因此全局通信量略高并不矛盾，但这也说明下一步需要继续减少 conversion payload 或改造 field-to-ring。\n")
    report.append("\n")

    report.append("## 64 线程 / 256GB 预期\n")
    report.append("当前 optimized Alice peak RSS 约 27.7GB，legacy 约 46.9GB；模数链缩短后，同样内存下理论上能容纳约 1.7x 的临时 ciphertext 并发。若服务器有 64 线程和 256GB，HE core 可以继续尝试：Block4 softmax*V/diag->col、Block1 FFN2、Block5 FFN1 的 product/final reduce 分组并发，以及 Block2 QK product 分头/分输出并发。保守估计 HE core 可再降 20-35%；但 online 总时延受 conversion 和 MPC 同步限制，整体 layer online 预计只能再降约 8-18%，除非同时优化 Block4 MPC->HE 和 Block5 HE->MPC 转换。\n")

    (REPORT_DIR / "report.md").write_text("\n".join(report))
    print(REPORT_DIR / "report.md")


if __name__ == "__main__":
    main()
