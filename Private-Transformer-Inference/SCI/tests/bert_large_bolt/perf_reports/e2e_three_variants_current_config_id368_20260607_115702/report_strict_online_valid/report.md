# 三配置真实权重端到端性能与正确性报告

- run root: `/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt/perf_reports/e2e_three_variants_current_config_id368_20260607_115702`
- scope: MRPC real weights/input, 12 encoder layers + MPC classifier head
- variants: 优化前 BLB HE 图、HE 图优化(Block4 V=24 + fused/direct Wo BSGS)、HE 图优化(Block4 V=24 + fused/direct Wo BSGS) + layerwise GELU degree
- correctness plaintext reference: `plain_real`
- step-error trace reference: `plain_secure_poly`
- 统一时间口径: `one-shot total = reusable offline timer + online driver wall`，表示一次不摊销推理从可复用 offline 准备到 online 安全推理完成的总耗时。
- online 口径: `online driver wall` 是安全推理 harness 的在线段墙钟时间，来自 12 层 loop + MPC head；旧报告中的 `program wall-clock` 实际就是这个 online 段，不能再当成 offline+online 总时间。
- offline 口径: `reusable offline timer` 只统计日志显式标记的 plaintext/weight/mask/preprocess 等可复用准备工作；本报告 V1.5 修正版将其加入 one-shot total，同时也单独保留该字段用于摊销分析。
- online 互斥归因口径: 以 driver step wall-clock 作为每个 block 的真实 online 墙钟；Alice 侧顺序 timer 只作为 conversion/HE/MPC 的归因权重。若 raw timer 因嵌套超过 block wall，按比例压缩；若不足，残差归入 MPC/protocol。主表中 `conversion + HE core + MPC` 严格等于 `online driver wall`。
- raw timer 诊断口径: `raw_*` 字段保留原始日志 scope 聚合值，用于定位嵌套 scope、等待和跨 party max 归因；raw 字段不能与主 online 字段混加。
- conversion 拆分: `protocol-overlap lower-bound` 只表示双方都处在同一个 timer scope 内的墙钟下界；`skew/protocol-wait proxy=max-party-lower-bound` 只能辅助判断等待位置，不能说明算法本身变慢。
- 统计修复: `L*_step2_OUT_qkv_0___Q_row_0_.txt` 是 Block2 内部 Q-row probe，不是 forward-boundary 输出；本报告的逐 step 传播误差不再让它代表 step2。`head_step1_OUT_h12__post_final_LN__CLS_row.txt` 若实际 dump 为 128x768 全量张量，误差统计只取 pooler 真正消费的 CLS 768 维，避免用全 token 平均值低估 head/pooler 前误差。真实权重参考默认使用 `plain_real`，避免再次把安全实数推理和 BLB integer/floor 参考混比。

## 总览
| variant | one-shot total = offline + online | reusable offline timer | online driver wall | conversion | HE core | MPC | phase sum | residual | Max RSS/party | pred/plain/label | RMSE plain | max plain | comm GiB | rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 5090.2 | 2595.6 | 2494.6 | 956.77 | 776.00 | 761.84 | 2494.6 | 0.000000 | 44.92 GiB | 0/0/0 | 0.042048 | 0.042512 | 125.55 | 20072.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 4153.2 | 2133.2 | 2020.0 | 1097.6 | 402.68 | 519.72 | 2020.0 | -0.000000 | 27.28 GiB | 0/0/0 | 0.028697 | 0.030719 | 130.55 | 19760.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 3769.0 | 1750.9 | 2018.1 | 1148.5 | 350.90 | 518.72 | 2018.1 | 0.000000 | 27.28 GiB | 0/0/0 | 0.209136 | 0.213209 | 130.32 | 19760.0 |

### 一致性校验
下表是本报告采用的可加口径校验：`offline + online = one-shot total`，且 `conversion + HE core + MPC = online driver wall`。residual 只应为 0 或浮点舍入误差。
| variant | offline + online | one-shot total | one-shot residual | conversion + HE + MPC | online driver wall | online residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 5090.2 | 5090.2 | 0.000000000 | 2494.6 | 2494.6 | 0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 4153.2 | 4153.2 | 0.000000000 | 2020.0 | 2020.0 | -0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 3769.0 | 3769.0 | 0.000000000 | 2018.1 | 2018.1 | 0.000000000 |

### Raw Timer 诊断
下表展示旧口径 raw nested/max-party timer 与互斥归因之间的差异。`raw overcount vs online` 只用于诊断，不参与端到端加速结论。
| variant | online driver wall | raw conversion timer | raw HE core timer | raw MPC timer | raw conversion+HE+MPC | raw overcount vs online | scaled-out nested timer | untracked assigned to MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 2494.6 | 2403.4 | 780.90 | 202.91 | 3387.3 | 892.64 | 89.71 | 600.08 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 2020.0 | 1909.5 | 407.26 | 200.16 | 2516.9 | 496.85 | 87.32 | 359.68 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 2018.1 | 1905.9 | 355.51 | 200.29 | 2461.7 | 443.54 | 87.44 | 358.45 |

## 优化比例
| comparison | metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | one_shot_total_s | 5090.2 | 4153.2 | 1.226x | 18.41% |
| HE 图优化 vs 优化前 | online_driver_wall_s | 2494.6 | 2020.0 | 1.235x | 19.02% |
| HE 图优化 vs 优化前 | offline_reusable_s | 2595.6 | 2133.2 | 1.217x | 17.81% |
| HE 图优化 vs 优化前 | conversion_total_s | 956.7708 | 1097.6 | 0.872x | -14.72% |
| HE 图优化 vs 优化前 | he_core_online_s | 776.0001 | 402.6766 | 1.927x | 48.11% |
| HE 图优化 vs 优化前 | mpc_online_s | 761.8425 | 519.7187 | 1.466x | 31.78% |
| HE 图优化 vs 优化前 | max_party_rss_gib | 44.9242 | 27.2813 | 1.647x | 39.27% |
| HE 图优化 vs 优化前 | rmse_vs_matching_plain | 0.0420 | 0.0287 | 1.465x | 31.75% |
| HE 图+degree 优化 vs 优化前 | one_shot_total_s | 5090.2 | 3769.0 | 1.351x | 25.96% |
| HE 图+degree 优化 vs 优化前 | online_driver_wall_s | 2494.6 | 2018.1 | 1.236x | 19.10% |
| HE 图+degree 优化 vs 优化前 | offline_reusable_s | 2595.6 | 1750.9 | 1.482x | 32.54% |
| HE 图+degree 优化 vs 优化前 | conversion_total_s | 956.7708 | 1148.5 | 0.833x | -20.04% |
| HE 图+degree 优化 vs 优化前 | he_core_online_s | 776.0001 | 350.9010 | 2.211x | 54.78% |
| HE 图+degree 优化 vs 优化前 | mpc_online_s | 761.8425 | 518.7214 | 1.469x | 31.91% |
| HE 图+degree 优化 vs 优化前 | max_party_rss_gib | 44.9242 | 27.2762 | 1.647x | 39.28% |
| HE 图+degree 优化 vs 优化前 | rmse_vs_matching_plain | 0.0420 | 0.2091 | 0.201x | -397.37% |
| degree 优化增量 vs HE 图优化 | one_shot_total_s | 4153.2 | 3769.0 | 1.102x | 9.25% |
| degree 优化增量 vs HE 图优化 | online_driver_wall_s | 2020.0 | 2018.1 | 1.001x | 0.09% |
| degree 优化增量 vs HE 图优化 | offline_reusable_s | 2133.2 | 1750.9 | 1.218x | 17.92% |
| degree 优化增量 vs HE 图优化 | conversion_total_s | 1097.6 | 1148.5 | 0.956x | -4.63% |
| degree 优化增量 vs HE 图优化 | he_core_online_s | 402.6766 | 350.9010 | 1.148x | 12.86% |
| degree 优化增量 vs HE 图优化 | mpc_online_s | 519.7187 | 518.7214 | 1.002x | 0.19% |
| degree 优化增量 vs HE 图优化 | max_party_rss_gib | 27.2813 | 27.2762 | 1.000x | 0.02% |
| degree 优化增量 vs HE 图优化 | rmse_vs_matching_plain | 0.0287 | 0.2091 | 0.137x | -628.76% |

### Raw Timer 诊断优化比例
这些 raw 指标只用于解释原始 timer scope 内部变化；主结论以互斥 `conversion_total_s/he_core_online_s/mpc_online_s` 和 `online_driver_wall_s` 为准。
| comparison | raw diagnostic metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | raw_conversion_total_s | 2403.4 | 1909.5 | 1.259x | 20.55% |
| HE 图优化 vs 优化前 | raw_he_core_online_s | 780.9027 | 407.2646 | 1.917x | 47.85% |
| HE 图优化 vs 优化前 | raw_mpc_online_s | 202.9117 | 200.1561 | 1.014x | 1.36% |
| HE 图优化 vs 优化前 | raw_diagnostic_timer_sum_s | 3387.3 | 2516.9 | 1.346x | 25.70% |
| HE 图优化 vs 优化前 | raw_timer_overcount_vs_online_s | 892.6372 | 496.8470 | 1.797x | 44.34% |
| HE 图+degree 优化 vs 优化前 | raw_conversion_total_s | 2403.4 | 1905.9 | 1.261x | 20.70% |
| HE 图+degree 优化 vs 优化前 | raw_he_core_online_s | 780.9027 | 355.5076 | 2.197x | 54.47% |
| HE 图+degree 优化 vs 优化前 | raw_mpc_online_s | 202.9117 | 200.2941 | 1.013x | 1.29% |
| HE 图+degree 优化 vs 优化前 | raw_diagnostic_timer_sum_s | 3387.3 | 2461.7 | 1.376x | 27.33% |
| HE 图+degree 优化 vs 优化前 | raw_timer_overcount_vs_online_s | 892.6372 | 443.5362 | 2.013x | 50.31% |
| degree 优化增量 vs HE 图优化 | raw_conversion_total_s | 1909.5 | 1905.9 | 1.002x | 0.19% |
| degree 优化增量 vs HE 图优化 | raw_he_core_online_s | 407.2646 | 355.5076 | 1.146x | 12.71% |
| degree 优化增量 vs HE 图优化 | raw_mpc_online_s | 200.1561 | 200.2941 | 0.999x | -0.07% |
| degree 优化增量 vs HE 图优化 | raw_diagnostic_timer_sum_s | 2516.9 | 2461.7 | 1.022x | 2.19% |
| degree 优化增量 vs HE 图优化 | raw_timer_overcount_vs_online_s | 496.8470 | 443.5362 | 1.120x | 10.73% |

## HE 复杂操作数量与 BLB 论文/原始测试口径对比
复杂操作统计只覆盖 HE 侧重操作：rotation、ct*ct、ct*pt、ct/plain multiply+rescale chain、coefficient mask、rescale。加法、明文 encode、metadata-only mod-switch 不计入。
下面第一张表是完整 12 层 HE pipeline 总量；`/layer` 是除以 12 后的单层平均。它包含 QKV、QK、softmax exp、softmax*V/Wo、FFN1、GeLU、FFN2、下一层 Block1 LN 等，不等同于论文中单个核心 kernel 的复杂度。
| variant | rot total | rot/layer | ct*ct total | ct*ct/layer | ct*pt total | ct*pt/layer | cmul+rescale total | masks total | rescale est total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_deg4 | 59136.0 | 4928.0 | 38664.0 | 3222.0 | 666156.0 | 55513.0 | 15420.0 | 18144.0 | 14904.0 |
| heopt_deg4 | 49848.0 | 4154.0 | 75528.0 | 6294.0 | 610860.0 | 50905.0 | 16872.0 | 20904.0 | 2232.0 |
| heopt_layerwise | 49848.0 | 4154.0 | 74736.0 | 6228.0 | 609276.0 | 50773.0 | 16872.0 | 20904.0 | 1968.0 |

### 按 Step 的单层平均复杂操作
| variant | step | operation | rot/layer | ct*ct/layer | ct*pt/layer | cmul+rescale/layer | masks/layer | rescale est/layer |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| heopt_deg4 | step2 | LN_part2 + QKV ct-pt matmul + QK ct-ct matmul | 1477.0 | 2048.0 | 13824.0 | 1278.0 | 0.0 | 12.0 |
| heopt_deg4 | step3 | softmax: MPC max/domain clamp/sum/reciprocal with HE power-exp | 0.0 | 72.0 | 12.0 | 0.0 | 0.0 | 72.0 |
| heopt_deg4 | step4 | softmax*V ct-ct + Wo ct-pt + attention residual + LN1 part1 | 1933.0 | 4096.0 | 0.0 | 128.0 | 1742.0 | 0.0 |
| heopt_deg4 | step6 | LN1_part2 + FFN1 ct-pt + GeLU polynomial ct-ct | 258.0 | 72.0 | 18624.0 | 0.0 | 0.0 | 96.0 |
| heopt_deg4 | step8 | FFN2 ct-pt + FFN residual + next LN2 part1 | 486.0 | 6.0 | 18445.0 | 0.0 | 0.0 | 6.0 |
| heopt_layerwise | step2 | LN_part2 + QKV ct-pt matmul + QK ct-ct matmul | 1477.0 | 2048.0 | 13824.0 | 1278.0 | 0.0 | 12.0 |
| heopt_layerwise | step3 | softmax: MPC max/domain clamp/sum/reciprocal with HE power-exp | 0.0 | 72.0 | 12.0 | 0.0 | 0.0 | 72.0 |
| heopt_layerwise | step4 | softmax*V ct-ct + Wo ct-pt + attention residual + LN1 part1 | 1933.0 | 4096.0 | 0.0 | 128.0 | 1742.0 | 0.0 |
| heopt_layerwise | step6 | LN1_part2 + FFN1 ct-pt + GeLU polynomial ct-ct | 258.0 | 6.0 | 18492.0 | 0.0 | 0.0 | 74.0 |
| heopt_layerwise | step8 | FFN2 ct-pt + FFN residual + next LN2 part1 | 486.0 | 6.0 | 18445.0 | 0.0 | 0.0 | 6.0 |
| legacy_deg4 | step2 | LN_part2 + QKV ct-pt matmul + QK ct-ct matmul | 1222.0 | 1024.0 | 13824.0 | 759.0 | 0.0 | 864.0 |
| legacy_deg4 | step3 | softmax: MPC max/domain clamp/sum/reciprocal with HE power-exp | 0.0 | 72.0 | 12.0 | 0.0 | 0.0 | 84.0 |
| legacy_deg4 | step4 | softmax*V ct-ct + Wo ct-pt + attention residual + LN1 part1 | 2962.0 | 2048.0 | 4608.0 | 526.0 | 1512.0 | 0.0 |
| legacy_deg4 | step6 | LN1_part2 + FFN1 ct-pt + GeLU polynomial ct-ct | 258.0 | 72.0 | 18624.0 | 0.0 | 0.0 | 288.0 |
| legacy_deg4 | step8 | FFN2 ct-pt + FFN residual + next LN2 part1 | 486.0 | 6.0 | 18445.0 | 0.0 | 0.0 | 6.0 |

### Paper 指标推导方法
paper 指标来自 BLB 论文 Table 5 的 BLB 列：`USENIX Security 2025 BLB paper, Table 5: https://www.usenix.org/system/files/usenixsecurity25-xu-tianshi.pdf`。这里只取论文明确列出的两个核心 ct-ct kernel：`Q_h K_h^T` 对应本报告的 `QK matmulcc`，`Softmax x V_h` 对应 `softmax*V matmulcc`。
论文 Table 5 中 `Rot.` 直接映射为本报告的 `num_rot`；`CMult.` 是 ciphertext-ciphertext multiplication，映射为 `num_ct_ct`。因此 paper 单层指标为：QK `Rot=640, ct*ct=1024`；softmax*V `Rot=1056, ct*ct=2048`。
注意：论文 Table 5 没有给 `num_cmul_rescale_chain`、`ct*pt`、coefficient mask、rescale、完整 pipeline 总量，也没有给原始代码 instrumentation 中额外 layout/mask/reduction rotation 的细分。因此这些字段不能标为 paper 指标。

### 核心 Kernel 三口径对比
`code` 口径来自原始 BLB 性能测试代码输出的单层 kernel 计数：`/var/tmp/root-home/CKKS-MPC/cc/CKKS-MPC-main/SCI/tests/bert_large_bolt/perf_compare_reports/cc_original_perf_fixedpath_20260519_195354/correct_perf_report/he_kernel_events.csv`。它与当前 instrumentation 更可比；其中 ct*ct 与论文一致，但 rotation 高于论文理论表，因为实现计数还包含 layout、mask、reduction 等 CKKS 具体步骤。
| variant | kernel | paper rot | code rot | current rot/layer | current/paper rot | current/code rot | paper ct*ct | code ct*ct | current ct*ct/layer | current/paper ct*ct | current/code ct*ct | code cmul-chain | current cmul-chain/layer | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| legacy_deg4 | QK matmulcc | 640.0 | 1006.0 | 1006.0 | 1.57x | 1.00x | 1024.0 | 1024.0 | 1024.0 | 1.00x | 1.00x | 759.0 | 759.0 | ct*ct 与论文和原始代码一致；rotation 与原始代码一致但高于论文理论值，因为代码 instrumentation 还计入实现层的 layout/mask/reduction rotations。 |
| legacy_deg4 | softmax*V matmulcc | 1056.0 | 1342.0 | 1342.0 | 1.27x | 1.00x | 2048.0 | 2048.0 | 2048.0 | 1.00x | 1.00x | 520.0 | 520.0 | ct*ct 与论文和原始代码一致；rotation 与原始代码一致但高于论文理论值，因为代码 instrumentation 还计入实现层的 layout/mask/reduction rotations。 |
| heopt_deg4 | QK matmulcc | 640.0 | 1006.0 | 1261.0 | 1.97x | 1.25x | 1024.0 | 1024.0 | 2048.0 | 2.00x | 2.00x | 759.0 | 1278.0 | HE-opt 使用 N=16384/slots=8192，逻辑矩阵跨更多 ciphertext 分片；QK ct*ct 相对论文/原始代码从 1024 增至 2048，rotation 相对原始代码约 1.25x。 |
| heopt_deg4 | softmax*V matmulcc | 1056.0 | 1342.0 | 1933.0 | 1.83x | 1.44x | 2048.0 | 2048.0 | 4096.0 | 2.00x | 2.00x | 520.0 | 128.0 | HE-opt 使用 N=16384/slots=8192 且融合 direct Wo；softmax*V raw ct*ct 相对论文/原始代码从 2048 增至 4096，旧 diag->col/Wo 步骤被并入优化 kernel。 |
| heopt_layerwise | QK matmulcc | 640.0 | 1006.0 | 1261.0 | 1.97x | 1.25x | 1024.0 | 1024.0 | 2048.0 | 2.00x | 2.00x | 759.0 | 1278.0 | HE-opt 使用 N=16384/slots=8192，逻辑矩阵跨更多 ciphertext 分片；QK ct*ct 相对论文/原始代码从 1024 增至 2048，rotation 相对原始代码约 1.25x。 |
| heopt_layerwise | softmax*V matmulcc | 1056.0 | 1342.0 | 1933.0 | 1.83x | 1.44x | 2048.0 | 2048.0 | 4096.0 | 2.00x | 2.00x | 520.0 | 128.0 | HE-opt 使用 N=16384/slots=8192 且融合 direct Wo；softmax*V raw ct*ct 相对论文/原始代码从 2048 增至 4096，旧 diag->col/Wo 步骤被并入优化 kernel。 |

差异原因总结：
- `legacy_deg4` 的 QK/softmax*V ct*ct 与论文 Table 5 和原始 BLB 代码一致；rotation 与原始代码一致但高于 paper 理论值，这是论文理论操作表和代码 instrumentation 口径不同导致的。
- 两个 HE-opt 版本使用 `N=16384, slots=8192`。相对原始 BLB full-slot `slots=16384`，同样逻辑矩阵需要更多 ciphertext 分片，所以 QK 的 `ct*ct` 从 1024/layer 变 2048/layer，softmax*V 从 2048/layer 变 4096/layer；但单个 N=16384 HE op 更便宜，所以总 HE online 仍下降。
- HE-opt Block4 将原 legacy 的 `softmax*V + diag->col repack + Wo BSGS` 改为 fused/direct Wo 路径，因此 rotation/mask 不能逐项按旧步骤相减；应比较完整 Block4 时间和完整 kernel 输出。
- `heopt_layerwise` 的 GeLU 复杂度按实际 MRPC schedule `[1,1,1,1,1,4,1,1,1,1,1,1]` 统计：degree1 层不再计入 degree4 power-chain 的 ct*ct，因此它的 Block5 GeLU ct*ct 低于全 degree4。

## 按 Block 拆分
Block 表中的 conversion、HE core、MPC 是互斥 online 归因，三者与 `online block wall` 的 residual 应接近 0；raw timer sum/scaled out/untracked->MPC 用于说明嵌套与未覆盖部分。
### 优化前 BLB HE 图 + degree4
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 959.11 | 240.29 | 718.82 | 132.27 | 91.68 | 16.35 | 240.29 | 0.000000 | 240.29 | 0.00 | 0.00 |
| Block2 | 1742.3 | 1155.1 | 587.18 | 258.80 | 298.84 | 597.45 | 1155.1 | 0.000000 | 567.91 | 0.00 | 587.18 |
| Block3 | 170.49 | 170.49 | 0.00 | 50.07 | 9.32 | 111.10 | 170.49 | -0.000000 | 260.19 | 89.71 | 0.00 |
| Block4 | 788.31 | 573.01 | 215.30 | 322.84 | 234.12 | 16.06 | 573.01 | 0.000000 | 572.99 | 0.00 | 0.02 |
| Block5 | 1409.3 | 335.07 | 1074.3 | 192.79 | 142.05 | 0.22 | 335.07 | 0.000000 | 334.85 | 0.00 | 0.22 |
| MPC_GeLU_mux | 5.30 | 5.30 | 0.00 | 0.00 | 0.00 | 5.30 | 5.30 | 0.000000 | 0.00 | 0.00 | 5.30 |
| MPC_LN_pre_FFN1 | 0.80 | 0.80 | 0.00 | 0.00 | 0.00 | 0.80 | 0.80 | 0.000000 | 0.00 | 0.00 | 0.80 |
| MPC_LN_pre_QKV | 0.76 | 0.76 | 0.00 | 0.00 | 0.00 | 0.76 | 0.76 | 0.000000 | 0.00 | 0.00 | 0.76 |
| Head(MPC) | 8.01 | 8.01 | 0.00 | 0.00 | 0.00 | 8.01 | 8.01 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 801.21 | 225.81 | 575.41 | 131.27 | 78.12 | 16.42 | 225.81 | 0.000000 | 225.80 | 0.00 | 0.00 |
| Block2 | 1236.1 | 889.18 | 346.95 | 405.55 | 126.53 | 357.10 | 889.18 | 0.000000 | 542.23 | 0.00 | 346.95 |
| Block3 | 167.87 | 167.87 | 0.00 | 49.25 | 8.82 | 109.80 | 167.87 | 0.000000 | 255.19 | 87.32 | 0.00 |
| Block4 | 712.63 | 419.52 | 293.11 | 310.55 | 93.06 | 15.91 | 419.52 | 0.000000 | 419.50 | 0.00 | 0.02 |
| Block5 | 1215.0 | 297.30 | 917.74 | 201.02 | 96.15 | 0.14 | 297.30 | 0.000000 | 297.16 | 0.00 | 0.14 |
| MPC_GeLU_mux | 5.29 | 5.29 | 0.00 | 0.00 | 0.00 | 5.29 | 5.29 | 0.000000 | 0.00 | 0.00 | 5.29 |
| MPC_LN_pre_FFN1 | 0.79 | 0.79 | 0.00 | 0.00 | 0.00 | 0.79 | 0.79 | 0.000000 | 0.00 | 0.00 | 0.79 |
| MPC_LN_pre_QKV | 0.77 | 0.77 | 0.00 | 0.00 | 0.00 | 0.77 | 0.77 | 0.000000 | 0.00 | 0.00 | 0.77 |
| Head(MPC) | 7.79 | 7.79 | 0.00 | 0.00 | 0.00 | 7.79 | 7.79 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 801.65 | 226.10 | 575.55 | 131.05 | 78.65 | 16.40 | 226.10 | 0.000000 | 226.10 | 0.00 | 0.00 |
| Block2 | 1288.8 | 942.78 | 345.99 | 459.69 | 126.82 | 356.28 | 942.78 | 0.000000 | 596.79 | 0.00 | 346.00 |
| Block3 | 167.88 | 167.88 | 0.00 | 49.27 | 8.83 | 109.78 | 167.88 | 0.000000 | 255.27 | 87.39 | 0.00 |
| Block4 | 713.17 | 419.26 | 293.92 | 309.99 | 93.22 | 16.04 | 419.26 | 0.000000 | 419.24 | 0.00 | 0.02 |
| Block5 | 777.28 | 241.88 | 535.40 | 198.50 | 43.38 | 0.00 | 241.88 | 0.000000 | 241.93 | 0.05 | 0.00 |
| MPC_GeLU_mux | 5.28 | 5.28 | 0.00 | 0.00 | 0.00 | 5.28 | 5.28 | 0.000000 | 0.00 | 0.00 | 5.28 |
| MPC_LN_pre_FFN1 | 0.80 | 0.80 | 0.00 | 0.00 | 0.00 | 0.80 | 0.80 | 0.000000 | 0.00 | 0.00 | 0.80 |
| MPC_LN_pre_QKV | 0.76 | 0.76 | 0.00 | 0.00 | 0.00 | 0.76 | 0.76 | 0.000000 | 0.00 | 0.00 | 0.76 |
| Head(MPC) | 7.79 | 7.79 | 0.00 | 0.00 | 0.00 | 7.79 | 7.79 | 0.000000 | 0.00 | 0.00 | 0.00 |

## Forward-Boundary 逐 Step 误差
这里使用 `propagated_step_error_stats.csv/step_error_by_step_propagated.csv`，只统计会传入下一步的 forward-boundary 张量；内部诊断 probe（例如 Block2 的 `Q_row_0`）不会进入本表。
| variant | step | domain | worst RMSE layer/name | RMSE | max_abs | rel RMSE/plain RMS | min corr | min corr layer/name |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| heopt_deg4 | step1 | MPC | L11/L11_step1_OUT_x_flat_avg.txt | 0.033031 | 27.157007 | 0.018139 | 0.997991 | L2/L2_step1_OUT_sigma_inv__or_sigma_.txt |
| heopt_deg4 | step2 | HE Block2 | L11/L11_step2_OUT_LNpart2_residual.txt | 0.024553 | 1.268960 | 0.036079 | 0.998513 | L11/L11_step2_OUT_packed_V.txt |
| heopt_deg4 | step3 | Hybrid Block3 (MPC+HE) | L10/L10_step3_OUT_softmax_qk_.txt | 0.002152 | 0.176289 | 0.048675 | 0.997733 | L10/L10_step3_OUT_softmax_qk_.txt |
| heopt_deg4 | step4 | HE Block4 | L11/L11_step4_OUT_x_flat_avg.txt | 0.029757 | 1.249972 | 0.036392 | 0.998986 | L10/L10_step4_OUT_x_flat_avg.txt |
| heopt_deg4 | step5 | MPC | L11/L11_step5_OUT_x_flat_avg.txt | 0.021778 | 1.249972 | 0.018885 | 0.998986 | L10/L10_step5_OUT_x_flat_avg.txt |
| heopt_deg4 | step6 | HE Block5 | L10/L10_step6_OUT_x_array.txt | 0.033065 | 3.384431 | 0.017889 | 0.999109 | L10/L10_step6_OUT_ffn_residual.txt |
| heopt_deg4 | step7 | MPC | L10/L10_step7_OUT_post_gelu.txt | 0.008615 | 3.384431 | 0.036195 | 0.997957 | L8/L8_step7_OUT_post_gelu.txt |
| heopt_deg4 | step8 | HE Block1 bridge | L10/L10_step8_OUT_sigma_flat.txt | 0.069162 | 50.226062 | 0.020799 | 0.995546 | L1/L1_step8_OUT_sigma_flat.txt |
| heopt_deg4 | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.024990 | 0.079769 | 0.041912 | 0.999121 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| heopt_deg4 | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.165008 | 0.938673 | 0.090032 | 0.999308 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| heopt_deg4 | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.026070 | 0.232668 | 0.038083 | 0.999341 | L12/head_step4_OUT_h100__post_tanh_.txt |
| heopt_deg4 | logits | MPC head | L13/final_logits_alice.txt | 0.035234 | 0.037178 | 0.009168 | 1.000000 | L13/final_logits_alice.txt |
| heopt_layerwise | step1 | MPC | L11/L11_step1_OUT_x_flat_avg.txt | 0.142841 | 48.664942 | 0.078439 | 0.976257 | L9/L9_step1_OUT_x_flat_avg.txt |
| heopt_layerwise | step2 | HE Block2 | L11/L11_step2_OUT_LNpart2_residual.txt | 0.147139 | 6.549748 | 0.216209 | 0.945078 | L11/L11_step2_OUT_packed_V.txt |
| heopt_layerwise | step3 | Hybrid Block3 (MPC+HE) | L9/L9_step3_OUT_softmax_qk_.txt | 0.009932 | 0.608831 | 0.224636 | 0.922276 | L8/L8_step3_OUT_softmax_qk_.txt |
| heopt_layerwise | step4 | HE Block4 | L11/L11_step4_OUT_x_flat_avg.txt | 0.177979 | 6.586777 | 0.217664 | 0.961975 | L9/L9_step4_OUT_x_flat_avg.txt |
| heopt_layerwise | step5 | MPC | L11/L11_step5_OUT_x_flat_avg.txt | 0.129136 | 6.586777 | 0.111982 | 0.961975 | L9/L9_step5_OUT_x_flat_avg.txt |
| heopt_layerwise | step6 | HE Block5 | L11/L11_step6_OUT_ffn_residual.txt | 0.181153 | 7.410954 | 0.098011 | 0.965342 | L9/L9_step6_OUT_ffn_residual.txt |
| heopt_layerwise | step7 | MPC | L10/L10_step7_OUT_post_gelu.txt | 0.054827 | 6.223665 | 0.230340 | 0.920340 | L8/L8_step7_OUT_post_gelu.txt |
| heopt_layerwise | step8 | HE Block1 bridge | L9/L9_step8_OUT_sigma_flat.txt | 0.255384 | 103.545154 | 0.076800 | 0.968318 | L11/L11_step8_OUT_sigma_flat.txt |
| heopt_layerwise | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.166351 | 0.836740 | 0.278996 | 0.963082 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| heopt_layerwise | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.541443 | 3.205274 | 0.295422 | 0.986582 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| heopt_layerwise | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.136089 | 0.744122 | 0.198797 | 0.981053 | L12/head_step4_OUT_h100__post_tanh_.txt |
| heopt_layerwise | logits | MPC head | L13/final_logits_alice.txt | 0.215690 | 0.219668 | 0.056125 | 1.000000 | L13/final_logits_alice.txt |
| legacy_deg4 | step1 | MPC | L11/L11_step1_OUT_x_flat_avg.txt | 0.031586 | 30.469873 | 0.017345 | 0.999618 | L9/L9_step1_OUT_x_flat_avg.txt |
| legacy_deg4 | step2 | HE Block2 | L10/L10_step2_OUT_LNpart2_residual.txt | 0.019468 | 1.030147 | 0.028606 | 0.999064 | L11/L11_step2_OUT_packed_V.txt |
| legacy_deg4 | step3 | Hybrid Block3 (MPC+HE) | L10/L10_step3_OUT_softmax_qk_.txt | 0.001554 | 0.147545 | 0.035143 | 0.998731 | L10/L10_step3_OUT_softmax_qk_.txt |
| legacy_deg4 | step4 | HE Block4 | L9/L9_step4_OUT_x_flat_avg.txt | 0.023602 | 1.101886 | 0.028865 | 0.999295 | L10/L10_step4_OUT_sigma_flat.txt |
| legacy_deg4 | step5 | MPC | L9/L9_step5_OUT_x_flat_avg.txt | 0.017325 | 1.101886 | 0.015024 | 0.999368 | L10/L10_step5_OUT_x_flat_avg.txt |
| legacy_deg4 | step6 | HE Block5 | L10/L10_step6_OUT_x_array.txt | 0.026134 | 3.802888 | 0.014139 | 0.999413 | L10/L10_step6_OUT_ffn_residual.txt |
| legacy_deg4 | step7 | MPC | L10/L10_step7_OUT_post_gelu.txt | 0.007028 | 3.802888 | 0.029527 | 0.998698 | L8/L8_step7_OUT_post_gelu.txt |
| legacy_deg4 | step8 | HE Block1 bridge | L10/L10_step8_OUT_sigma_flat.txt | 0.076624 | 56.253528 | 0.023043 | 0.999615 | L10/L10_step8_OUT_sigma_flat.txt |
| legacy_deg4 | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.020807 | 0.065237 | 0.034897 | 0.999391 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| legacy_deg4 | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.146244 | 0.835889 | 0.079794 | 0.999466 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| legacy_deg4 | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.022162 | 0.217776 | 0.032374 | 0.999536 | L12/head_step4_OUT_h100__post_tanh_.txt |
| legacy_deg4 | logits | MPC head | L13/final_logits_alice.txt | 0.048606 | 0.049167 | 0.012648 | 1.000000 | L13/final_logits_alice.txt |

## HE 模数链与 Scale 配置
| variant | block | purpose | modulus chain | scale / conversion boundary |
| --- | --- | --- | --- | --- |
| legacy_deg4 | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, [60,60,60,60,60]` | legacy Block1 graph: GeLU/FFN2/residual/LN-part1 all use he4; CKKS->MPC boundary bit_out=30, s_out=13 |
| legacy_deg4 | Block2 | LN part2 + Q/K/V + QK | `[60,35,60,60,60,60,60,60]` | LN x/sigma/gamma/beta -> s=10 MPC->HE; Wq/Wk/Wv scale=44; legacy high-scale QK path |
| legacy_deg4 | Block3 | softmax: MPC max/sum/reciprocal + HE exp polynomial | `N=32768, [60,40,40,40,40,40,40,40,60]` | QK HE->MPC uses bit_out=20/s=11, softmax output returns ell=30/s=13 |
| legacy_deg4 | Block4 | softmax*V + Wo + attention residual + LN1 part1 | `[60,60,60,60,60,60,60]` | legacy Block4 scale plan; LN1 output boundary ell=30/s=13 |
| legacy_deg4 | Block5 | LN1 part2 + FFN1 + GeLU polynomial | `[60,60,60,60,56,38,40,60]` | degree4 polynomial; GeLU branches CKKS->MPC bit_out=30 with stage timing |
| heopt_deg4 | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, coeff_modulus [60,60,40,60]` | user Block1 chain40: GeLU=40, FFN2 weight=20 -> FFN2/residual add scale=60; mean 60+1/D20 -> 80 rescale to 40; centered square keeps 80; var 80+1/D20 -> 100 rescale to 40; CKKS->MPC 前 local mod-switch 到单 60-bit prime，边界 ell/s=30/13. |
| heopt_deg4 | Block2 | LN part2 + Q/K/V + QK | `N=16384, slots=8192, [60,49,52,51,60]` | half-slot MHP path: x/std 62, gamma rescale to 31, Q/K path 53/68/83->31/28; total logical slots unchanged, ciphertext count increases |
| heopt_deg4 | Block3 | softmax: MPC max/sum/reciprocal + HE exp polynomial | `N=32768 by default; N=16384 when BLB_OPT_HE_HALF3/BLB_OPT_HE_HALF34 is enabled; [60,31,31,31,31,31,55,60]` | exp power chain rescale to 31; softmax output boundary unchanged for Block4 |
| heopt_deg4 | Block4 | softmax*V + fused/direct Wo BSGS + attention residual + LN1 part1 | `N=16384, slots=8192, [60,54,56,57,60] (drop/seal order follows user V=24 graph)` | softmax=35, V=24, mask2=49/39, softmax*V 88->31, Wo=22, AttnOut=67, residual=67, LN mean/var final=28 |
| heopt_deg4 | Block5 | LN1 part2 + FFN1 + GeLU polynomial | `[60,51,31,42,31,60]` | degree4 polynomial with optimized rescale placement; GeLU branches CKKS->MPC bit_out=30 |
| heopt_layerwise | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, coeff_modulus [60,60,40,60]` | same Block1 chain40 bridge as heopt_deg4; CKKS->MPC 前 local mod-switch 到单 60-bit prime；layerwise only changes Block5 GeLU degree schedule |
| heopt_layerwise | Block2 | LN part2 + Q/K/V + QK | `N=16384, slots=8192, [60,49,52,51,60]` | same as heopt_deg4 |
| heopt_layerwise | Block3 | softmax: MPC max/sum/reciprocal + HE exp polynomial | `N=32768 by default; N=16384 when BLB_OPT_HE_HALF3/BLB_OPT_HE_HALF34 is enabled; [60,31,31,31,31,31,55,60]` | same as heopt_deg4 |
| heopt_layerwise | Block4 | softmax*V + fused/direct Wo BSGS + attention residual + LN1 part1 | `N=16384, slots=8192, [60,54,56,57,60] (V=24 user graph)` | same as heopt_deg4 |
| heopt_layerwise | Block5 | LN1 part2 + FFN1 + layerwise GeLU polynomial | `[60,51,31,42,31,60] plus degree-specific GeLU graph` | MRPC stage1 layerwise degree config from configs/approx_per_dataset.json |

## 逐层关键误差
完整明细见 `error_key_signals.csv`；这里列每层最终输出、post-GeLU 和 Block2 residual 的 RMSE/max_abs。
| variant | layer | worst signal | worst rmse | worst max_abs | step8 rmse | step8 max_abs | post_gelu rmse | residual rmse |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| heopt_deg4 | 0 | step8_next_sigma | 0.048077 | 1.225777 | 0.027937 | 1.225777 | 0.008505 | 0.000456 |
| heopt_deg4 | 1 | step8_next_sigma | 0.108764 | 2.871535 | 0.042082 | 2.871535 | 0.007694 | 0.009745 |
| heopt_deg4 | 2 | step8_next_sigma | 0.041416 | 1.443284 | 0.027314 | 1.443284 | 0.005928 | 0.013814 |
| heopt_deg4 | 3 | step8_next_sigma | 0.053899 | 1.105009 | 0.030245 | 1.105009 | 0.007561 | 0.013117 |
| heopt_deg4 | 4 | step8_next_sigma | 0.068770 | 1.124231 | 0.029658 | 1.124231 | 0.007814 | 0.016495 |
| heopt_deg4 | 5 | step8_next_sigma | 0.041172 | 0.815103 | 0.030537 | 0.815103 | 0.007323 | 0.018544 |
| heopt_deg4 | 6 | step6_ffn1_input | 0.034835 | 0.499441 | 0.033580 | 0.499441 | 0.008062 | 0.021927 |
| heopt_deg4 | 7 | step8_layer_out | 0.038750 | 0.852385 | 0.038750 | 0.852385 | 0.009455 | 0.025259 |
| heopt_deg4 | 8 | step8_layer_out | 0.042806 | 1.059152 | 0.042806 | 0.966154 | 0.010195 | 0.030120 |
| heopt_deg4 | 9 | step8_next_sigma | 1.491288 | 10.895407 | 0.073539 | 10.895407 | 0.008685 | 0.036009 |
| heopt_deg4 | 10 | step8_next_sigma | 4.544179 | 50.226062 | 0.099945 | 27.157007 | 0.009838 | 0.036374 |
| heopt_deg4 | 11 | step4_attn_out | 0.047788 | 1.268960 | 0.042114 | 1.001461 | 0.011029 | 0.039459 |
| heopt_layerwise | 0 | step8_next_sigma | 0.087857 | 1.722481 | 0.077983 | 1.722481 | 0.036733 | 0.000456 |
| heopt_layerwise | 1 | step8_next_sigma | 0.139887 | 4.004469 | 0.112470 | 4.004469 | 0.040385 | 0.030667 |
| heopt_layerwise | 2 | step8_next_sigma | 0.211756 | 3.003832 | 0.110050 | 3.003832 | 0.035234 | 0.051796 |
| heopt_layerwise | 3 | step8_layer_out | 0.147271 | 2.405921 | 0.147271 | 2.405921 | 0.045313 | 0.059378 |
| heopt_layerwise | 4 | step8_layer_out | 0.171746 | 2.881861 | 0.171746 | 2.581008 | 0.052056 | 0.084156 |
| heopt_layerwise | 5 | step6_ffn1_input | 0.199014 | 2.437811 | 0.185639 | 2.190940 | 0.050846 | 0.109560 |
| heopt_layerwise | 6 | step8_layer_out | 0.198228 | 2.560572 | 0.198228 | 2.560572 | 0.054931 | 0.133697 |
| heopt_layerwise | 7 | step8_layer_out | 0.236231 | 4.066414 | 0.236231 | 4.066414 | 0.064312 | 0.149092 |
| heopt_layerwise | 8 | step8_next_sigma | 0.288496 | 6.335381 | 0.266659 | 6.335381 | 0.069987 | 0.183063 |
| heopt_layerwise | 9 | step8_next_sigma | 9.737149 | 103.545154 | 0.326068 | 34.410493 | 0.055132 | 0.221887 |
| heopt_layerwise | 10 | step8_next_sigma | 8.287366 | 88.946521 | 0.308841 | 48.664942 | 0.052452 | 0.230817 |
| heopt_layerwise | 11 | step8_layer_out | 0.293459 | 7.718688 | 0.293459 | 7.718688 | 0.081607 | 0.246680 |
| legacy_deg4 | 0 | step8_next_sigma | 0.034003 | 0.412076 | 0.018883 | 0.412076 | 0.005806 | 0.000457 |
| legacy_deg4 | 1 | step8_next_sigma | 0.025373 | 0.620278 | 0.020069 | 0.620278 | 0.005671 | 0.006580 |
| legacy_deg4 | 2 | step8_next_sigma | 0.051519 | 0.895460 | 0.018442 | 0.895460 | 0.004304 | 0.009395 |
| legacy_deg4 | 3 | step8_next_sigma | 0.052813 | 0.790230 | 0.022547 | 0.790230 | 0.005442 | 0.009834 |
| legacy_deg4 | 4 | step8_next_sigma | 0.070294 | 1.115808 | 0.023825 | 1.115808 | 0.006381 | 0.012814 |
| legacy_deg4 | 5 | step8_next_sigma | 0.034474 | 0.702772 | 0.025179 | 0.702772 | 0.006248 | 0.015028 |
| legacy_deg4 | 6 | step6_ffn1_input | 0.028191 | 0.317754 | 0.027015 | 0.317489 | 0.006623 | 0.018156 |
| legacy_deg4 | 7 | step8_layer_out | 0.030351 | 0.653811 | 0.030351 | 0.653811 | 0.007411 | 0.020418 |
| legacy_deg4 | 8 | step8_next_sigma | 0.048461 | 1.601774 | 0.033905 | 1.601774 | 0.008083 | 0.023741 |
| legacy_deg4 | 9 | step8_next_sigma | 2.057202 | 19.295056 | 0.075575 | 11.521628 | 0.007643 | 0.028268 |
| legacy_deg4 | 10 | step8_next_sigma | 5.537021 | 56.253528 | 0.111840 | 30.469873 | 0.009359 | 0.029097 |
| legacy_deg4 | 11 | step4_attn_out | 0.038085 | 1.012560 | 0.035559 | 0.896603 | 0.009428 | 0.031127 |

## 转换位宽/scale 摘要
完整事件见 `conversion_width_events.csv`，聚合见 `conversion_width_summary.csv`。下表只展示 heopt+degree 中主要转换 payload。
| variant | direction | block | payload | count | ell | ext/encode | s_in | s_fft | s_out |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_1 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_2 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_3 | 1 | 30 |  | 11 |  | 28 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_4 | 1 | 30 |  | 13 |  | 35 |
| heopt_layerwise | MPC->HE | Block4 | softmax_mhp | 12 | 30 | 60 | 13 |  | 35 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_5 | 1 | 30 |  | 13 |  | 24 |
| heopt_layerwise | MPC->HE | Block4 | v_transpose_mhp | 12 | 30 | 60 | 13 |  | 24 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_6 | 1 | 58 |  | 20 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_7 | 1 | 30 |  | 13 |  | 30 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_8 | 1 | 30 |  | 13 |  | 30 |
| heopt_layerwise | HE->MPC |  | x_array | 11 | 30 | 64 | 30 | 25 | 13 |
| heopt_layerwise | HE->MPC |  | gelu_poly_flat | 11 | 30 | 64 | 30 | 25 | 13 |
| heopt_layerwise | HE->MPC |  | gelu_poly_neg_flat | 11 | 30 | 64 | 30 | 25 | 13 |
| heopt_layerwise | HE->MPC |  | ffn_residual | 12 | 30 | 64 | 32 | 25 | 13 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_9 | 1 | 30 |  | 13 |  | 40 |
| heopt_layerwise | MPC->HE | Block1 | gelu_output | 12 | 30 | -1 | 13 |  | 40 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_10 | 1 | 30 |  | 13 |  | 60 |
| heopt_layerwise | MPC->HE | Block1 | ffn2_residual | 12 | 30 | 60 | 13 |  | 60 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_11 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_12 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_13 | 1 | 30 |  | 11 |  | 28 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_14 | 1 | 30 |  | 13 |  | 35 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_15 | 1 | 30 |  | 13 |  | 24 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_16 | 1 | 58 |  | 20 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_17 | 1 | 30 |  | 13 |  | 30 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_18 | 1 | 30 |  | 13 |  | 30 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_19 | 1 | 30 |  | 13 |  | 40 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_20 | 1 | 30 |  | 13 |  | 60 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_21 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_22 | 1 | 30 |  | 10 |  | 31 |

## 输出文件
- `variant_summary.csv`
- `block_split_by_variant.csv`
- `optimization_ratios.csv`
- `conversion_width_events.csv`
- `conversion_width_summary.csv`
- `timer_phase_events.csv`
- `driver_step_events.csv`
- `propagated_step_summary_by_variant.csv`
- `error_key_signals.csv`
- `error_by_layer_summary.csv`
- `complex_ops_by_step.csv`
- `complex_ops_by_component.csv`
- `complex_ops_kernel_vs_blb.csv`