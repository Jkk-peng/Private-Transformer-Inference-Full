# BLB fast correctness simulation

本文档描述 `fast-correctness-sim` 分支中的半安全正确性验证模式。该模式只用于排查误差来源，不用于正式性能数据。

## 目标

全安全端到端路径中，HE block 之外还包含两方 MPC、CKKS/MPC conversion 和最终 MPC head。这些部分慢且带有定点截断/比较/协议随机性。半安全模式保留 HE 图不变，只把 MPC 与 conversion 边界替换为明文定点仿真，用来回答两个问题:

- HE 图本身在三变体下是否产生同样的中间值。
- 安全 MPC/conversion/head 与同精度明文定点仿真之间的差距有多大。

如果半安全结果接近全安全结果，说明误差主要来自 HE 图或图 reference。如果半安全明显优于全安全，优先排查 MPC truncation、comparison、conversion 或 head。

## 开关

默认不开启，不影响性能版本:

```bash
export BLB_FAST_CORRECTNESS_SIM=0
```

开启半安全模式:

```bash
export BLB_FAST_CORRECTNESS_SIM=1
```

兼容别名:

```bash
export BLB_SEMISECURE_CORRECTNESS_SIM=1
```

## 被替换的路径

`BLB_FAST_CORRECTNESS_SIM=1` 默认进入 plaintext-emulated fast-sim
(`BLB_FAST_SIM_EMULATED=1` 的 auto 行为)。该模式公开重构中间值，在本地明文中模拟 MPC 的 fixed-point ring、scale、bitwidth 和 truncation 输出，再重新分享给后续 HE/MPC 边界。这样可以省去主要 MPC comparison / truncation / nonlinear 协议成本，同时保留 HE block 的真实 CKKS 图。

需要强制回到 full-secure 同路径校准时，设置:

```bash
export BLB_FAST_SIM_STRICT_SECURE=1
```

或者逐项设置 `BLB_FAST_SIM_CKKS2MPC_SECURE=1`、
`BLB_FAST_SIM_MPC2CKKS_SECURE=1`、`BLB_FAST_SIM_LN_MPC=1`、
`BLB_FAST_SIM_GELU_MPC=1`、`BLB_FAST_SIM_HEAD_MPC=1`、
`BLB_FAST_SIM_ALIGN_SECURE=1`、`BLB_FAST_SIM_SOFTMAX_MPC=0`。

默认 emulated fast-sim 替换的路径:

- `ckks_to_mpc`: 默认走 C.4-shaped plaintext simulation：`ckks_intt` 后做公开 field-to-ring、integer FFT decode、scale truncate 和 bitwidth align，再重新分享。旧的浮点 slot decode 保留为诊断开关 `BLB_FAST_SIM_CKKS2MPC_IDEAL_DECODE=1`。
- `mpc_to_ckks`: 默认公开重构 MPC FixArray，并用稳定的 public plaintext encode 生成 CKKS plaintext；Bob 持有 payload，Alice 持有 zero plaintext。实验性的 C.3/C.4 public IFFT/CRT encode 只在 `BLB_FAST_SIM_MPC2CKKS_PUBLIC_C3C4=1` 且未设置 `BLB_FAST_SIM_MPC2CKKS_IDEAL_ENCODE=1` 时启用。
- `blb_align_fixarray`: 公开重构并按目标 `(ell, scale)` 做 signed raw rescale，再重新分享。
- `layer_norm_nonlinear`: 公开重构 centered x 与 sigma，在明文定点上模拟 reciprocal-sqrt protocol 输出，再重新分享。
- `softmax_he`: 保留当前 HE exp 近似，但用明文定点模拟 row max / shift / domain clamp / sum / reciprocal / division。
- `gelu_nonlinear`: 公开重构 GeLU HE 多项式输出，在明文定点上模拟分段选择，再重新分享。
- final head: 公开重构 encoder-final head 输入，在 Alice 侧用同一明文模型权重做定点 final LN / pooler / tanh / classifier，并输出相同格式 logits。

只有显式设置 `BLB_SOFTMAX_ORACLE=1` 或
`BLB_FAST_SIM_SOFTMAX_ORACLE=1` 时，才会使用 plaintext softmax oracle。

## 推荐对比流程

在新服务器 Docker 内运行:

```bash
cd /workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt

source ./scripts/env_64thread_base.sh  # 如果本地没有该文件，则按 three_variant_64thread_run_config.md 手动 export

ID=408
ROOT="reports/fast_sim_id${ID}_$(date +%Y%m%d_%H%M%S)"

# 1. 全安全 correctness run，保留局部 layer/step dump
RUN_COMPARE=1 \
BLB_CKKS_DEBUG_DUMP=1 \
BLB_FAST_CORRECTNESS_SIM=0 \
RUN_VARIANTS="legacy_deg4 heopt_deg4 heopt_layerwise" \
BASE_PORT=24100 \
scripts/run_e2e_three_variants_full.sh "${ID}" "${ROOT}/secure"

# 2. 半安全 correctness simulation run，同一个 input id
RUN_COMPARE=1 \
BLB_CKKS_DEBUG_DUMP=1 \
BLB_FAST_CORRECTNESS_SIM=1 \
RUN_VARIANTS="legacy_deg4 heopt_deg4 heopt_layerwise" \
BASE_PORT=24200 \
scripts/run_e2e_three_variants_full.sh "${ID}" "${ROOT}/fast_sim"

# 3. 生成原有详细报告
python3 scripts/make_e2e_three_variant_perf_report_v2.py \
  --run-root "${ROOT}/secure" --out-dir "${ROOT}/secure/report_v2" \
  > "${ROOT}/secure/report_v2.stdout.log" \
  2> "${ROOT}/secure/report_v2.stderr.log"
python3 scripts/make_e2e_three_variant_perf_report_v2.py \
  --run-root "${ROOT}/fast_sim" --out-dir "${ROOT}/fast_sim/report_v2" \
  > "${ROOT}/fast_sim/report_v2.stdout.log" \
  2> "${ROOT}/fast_sim/report_v2.stderr.log"

# 4. 生成 secure vs fast-sim 仿真效果报告
python3 scripts/make_fast_sim_effect_report.py \
  "${ROOT}/secure" "${ROOT}/fast_sim" "${ROOT}/fast_sim_effect_report.md"
```

## 判定标准

同一个 input id 下比较:

- secure final logits vs exact plaintext model reference。
- fast-sim final logits vs exact plaintext model reference。
- fast-sim final logits vs secure final logits。
- local layer/step compare 中 corr、RMSE、max_abs 的变化。

期望:

- `legacy_deg4` 的 fast-sim 与 secure final logits 很接近；若 fast-sim 接近 reference 而 secure 偏大，优先排查 MPC/conversion/head。
- `heopt_deg4` 的 fast-sim 与 secure 应保持同方向误差；若只有 secure 爆裂，优先排查并发时序或 conversion。
- `heopt_layerwise` 允许 graph approximation 误差略大，但 fast-sim 不应出现局部 head/step 突然爆裂。

## 注意

- 该模式不是安全协议，不能用于安全性或性能结论。
- 该模式会公开中间值，运行目录必须只作为 debug artifact。
- 不要把 `BLB_FAST_CORRECTNESS_SIM=1` 混入正式 performance report。
- 若为了修正安全路径需要增加 performance-mode 开销，必须先单独记录并请示。
