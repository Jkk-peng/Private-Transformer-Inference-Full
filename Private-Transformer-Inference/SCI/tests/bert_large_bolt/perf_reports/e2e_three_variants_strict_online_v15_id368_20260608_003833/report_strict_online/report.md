# 三配置真实权重端到端性能与正确性报告

- run root: `/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt/perf_reports/e2e_three_variants_strict_online_v15_id368_20260608_003833`
- scope: MRPC real weights/input, 12 encoder layers + MPC classifier head
- variants: 优化前 BLB HE 图、HE 图优化(Block4 V=24 + fused/direct Wo BSGS)、HE 图优化(Block4 V=24 + fused/direct Wo BSGS) + layerwise GELU degree
- correctness plaintext reference: `plain_real`
- step-error trace reference: `perf_reports/e2e_three_variants_strict_online_v15_id368_20260608_003833/plain_real`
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
| 优化前 BLB HE 图 + degree4 | 9546.2 | 4946.1 | 4600.1 | 1775.5 | 1383.1 | 1441.5 | 4600.1 | 0.000000 | 44.97 GiB | 0/0/0 | 0.037354 | 0.038112 | 125.55 | 20072.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 7639.8 | 3968.0 | 3671.8 | 1969.1 | 708.43 | 994.34 | 3671.8 | -0.000000 | 27.42 GiB | 0/0/0 | 1.301818 | 1.429241 | 130.55 | 19760.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 6832.6 | 3367.7 | 3464.8 | 1874.8 | 650.45 | 939.54 | 3464.8 | 0.000000 | 27.47 GiB | 0/0/0 | 0.588064 | 0.643038 | 130.32 | 19760.0 |

### 一致性校验
下表是本报告采用的可加口径校验：`offline + online = one-shot total`，且 `conversion + HE core + MPC = online driver wall`。residual 只应为 0 或浮点舍入误差。
| variant | offline + online | one-shot total | one-shot residual | conversion + HE + MPC | online driver wall | online residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 9546.2 | 9546.2 | 0.000000000 | 4600.1 | 4600.1 | 0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 7639.8 | 7639.8 | 0.000000000 | 3671.8 | 3671.8 | -0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 6832.6 | 6832.6 | 0.000000000 | 3464.8 | 3464.8 | 0.000000000 |

### Raw Timer 诊断
下表展示旧口径 raw nested/max-party timer 与互斥归因之间的差异。`raw overcount vs online` 只用于诊断，不参与端到端加速结论。
| variant | online driver wall | raw conversion timer | raw HE core timer | raw MPC timer | raw conversion+HE+MPC | raw overcount vs online | scaled-out nested timer | untracked assigned to MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 4600.1 | 4426.4 | 1394.0 | 383.25 | 6203.7 | 1603.6 | 172.54 | 1139.6 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 3671.8 | 3472.9 | 718.48 | 356.71 | 4548.1 | 876.31 | 157.71 | 709.27 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 3464.8 | 3265.6 | 660.40 | 356.28 | 4282.3 | 817.48 | 156.40 | 654.84 |

## 优化比例
| comparison | metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | one_shot_total_s | 9546.2 | 7639.8 | 1.250x | 19.97% |
| HE 图优化 vs 优化前 | online_driver_wall_s | 4600.1 | 3671.8 | 1.253x | 20.18% |
| HE 图优化 vs 优化前 | offline_reusable_s | 4946.1 | 3968.0 | 1.247x | 19.78% |
| HE 图优化 vs 优化前 | conversion_total_s | 1775.5 | 1969.1 | 0.902x | -10.90% |
| HE 图优化 vs 优化前 | he_core_online_s | 1383.1 | 708.4349 | 1.952x | 48.78% |
| HE 图优化 vs 优化前 | mpc_online_s | 1441.5 | 994.3388 | 1.450x | 31.02% |
| HE 图优化 vs 优化前 | max_party_rss_gib | 44.9709 | 27.4186 | 1.640x | 39.03% |
| HE 图优化 vs 优化前 | rmse_vs_matching_plain | 0.0374 | 1.3018 | 0.029x | -3385.1% |
| HE 图+degree 优化 vs 优化前 | one_shot_total_s | 9546.2 | 6832.6 | 1.397x | 28.43% |
| HE 图+degree 优化 vs 优化前 | online_driver_wall_s | 4600.1 | 3464.8 | 1.328x | 24.68% |
| HE 图+degree 优化 vs 优化前 | offline_reusable_s | 4946.1 | 3367.7 | 1.469x | 31.91% |
| HE 图+degree 优化 vs 优化前 | conversion_total_s | 1775.5 | 1874.8 | 0.947x | -5.60% |
| HE 图+degree 优化 vs 优化前 | he_core_online_s | 1383.1 | 650.4465 | 2.126x | 52.97% |
| HE 图+degree 优化 vs 优化前 | mpc_online_s | 1441.5 | 939.5382 | 1.534x | 34.82% |
| HE 图+degree 优化 vs 优化前 | max_party_rss_gib | 44.9709 | 27.4709 | 1.637x | 38.91% |
| HE 图+degree 优化 vs 优化前 | rmse_vs_matching_plain | 0.0374 | 0.5881 | 0.064x | -1474.3% |
| degree 优化增量 vs HE 图优化 | one_shot_total_s | 7639.8 | 6832.6 | 1.118x | 10.57% |
| degree 优化增量 vs HE 图优化 | online_driver_wall_s | 3671.8 | 3464.8 | 1.060x | 5.64% |
| degree 优化增量 vs HE 图优化 | offline_reusable_s | 3968.0 | 3367.7 | 1.178x | 15.13% |
| degree 优化增量 vs HE 图优化 | conversion_total_s | 1969.1 | 1874.8 | 1.050x | 4.79% |
| degree 优化增量 vs HE 图优化 | he_core_online_s | 708.4349 | 650.4465 | 1.089x | 8.19% |
| degree 优化增量 vs HE 图优化 | mpc_online_s | 994.3388 | 939.5382 | 1.058x | 5.51% |
| degree 优化增量 vs HE 图优化 | max_party_rss_gib | 27.4186 | 27.4709 | 0.998x | -0.19% |
| degree 优化增量 vs HE 图优化 | rmse_vs_matching_plain | 1.3018 | 0.5881 | 2.214x | 54.83% |

### Raw Timer 诊断优化比例
这些 raw 指标只用于解释原始 timer scope 内部变化；主结论以互斥 `conversion_total_s/he_core_online_s/mpc_online_s` 和 `online_driver_wall_s` 为准。
| comparison | raw diagnostic metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | raw_conversion_total_s | 4426.4 | 3472.9 | 1.275x | 21.54% |
| HE 图优化 vs 优化前 | raw_he_core_online_s | 1394.0 | 718.4780 | 1.940x | 48.46% |
| HE 图优化 vs 优化前 | raw_mpc_online_s | 383.2549 | 356.7148 | 1.074x | 6.92% |
| HE 图优化 vs 优化前 | raw_diagnostic_timer_sum_s | 6203.7 | 4548.1 | 1.364x | 26.69% |
| HE 图优化 vs 优化前 | raw_timer_overcount_vs_online_s | 1603.6 | 876.3055 | 1.830x | 45.35% |
| HE 图+degree 优化 vs 优化前 | raw_conversion_total_s | 4426.4 | 3265.6 | 1.355x | 26.22% |
| HE 图+degree 优化 vs 优化前 | raw_he_core_online_s | 1394.0 | 660.4042 | 2.111x | 52.62% |
| HE 图+degree 优化 vs 优化前 | raw_mpc_online_s | 383.2549 | 356.2796 | 1.076x | 7.04% |
| HE 图+degree 优化 vs 优化前 | raw_diagnostic_timer_sum_s | 6203.7 | 4282.3 | 1.449x | 30.97% |
| HE 图+degree 优化 vs 优化前 | raw_timer_overcount_vs_online_s | 1603.6 | 817.4810 | 1.962x | 49.02% |
| degree 优化增量 vs HE 图优化 | raw_conversion_total_s | 3472.9 | 3265.6 | 1.063x | 5.97% |
| degree 优化增量 vs HE 图优化 | raw_he_core_online_s | 718.4780 | 660.4042 | 1.088x | 8.08% |
| degree 优化增量 vs HE 图优化 | raw_mpc_online_s | 356.7148 | 356.2796 | 1.001x | 0.12% |
| degree 优化增量 vs HE 图优化 | raw_diagnostic_timer_sum_s | 4548.1 | 4282.3 | 1.062x | 5.84% |
| degree 优化增量 vs HE 图优化 | raw_timer_overcount_vs_online_s | 876.3055 | 817.4810 | 1.072x | 6.71% |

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
| Block1 | 1943.5 | 472.62 | 1470.9 | 253.75 | 187.91 | 30.96 | 472.62 | 0.000000 | 472.62 | 0.00 | 0.00 |
| Block2 | 3242.6 | 2128.5 | 1114.1 | 509.23 | 486.65 | 1132.6 | 2128.5 | 0.000000 | 1014.3 | 0.00 | 1114.1 |
| Block3 | 321.93 | 321.93 | 0.00 | 93.51 | 20.30 | 208.12 | 321.93 | 0.000000 | 494.47 | 172.54 | 0.00 |
| Block4 | 1514.6 | 1090.7 | 423.90 | 591.25 | 469.12 | 30.35 | 1090.7 | 0.000000 | 1090.7 | 0.00 | 0.03 |
| Block5 | 2484.3 | 547.09 | 1937.2 | 327.75 | 219.12 | 0.22 | 547.09 | 0.000000 | 546.87 | 0.00 | 0.22 |
| MPC_GeLU_mux | 9.27 | 9.27 | 0.00 | 0.00 | 0.00 | 9.27 | 9.27 | 0.000000 | 0.00 | 0.00 | 9.27 |
| MPC_LN_pre_FFN1 | 1.87 | 1.87 | 0.00 | 0.00 | 0.00 | 1.87 | 1.87 | 0.000000 | 0.00 | 0.00 | 1.87 |
| MPC_LN_pre_QKV | 1.77 | 1.77 | 0.00 | 0.00 | 0.00 | 1.77 | 1.77 | 0.000000 | 0.00 | 0.00 | 1.77 |
| Head(MPC) | 13.99 | 13.99 | 0.00 | 0.00 | 0.00 | 13.99 | 13.99 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 1565.9 | 414.80 | 1151.1 | 228.78 | 155.58 | 30.43 | 414.80 | 0.000000 | 414.79 | 0.00 | 0.00 |
| Block2 | 2365.4 | 1682.3 | 683.10 | 781.27 | 199.58 | 701.47 | 1682.3 | 0.000000 | 999.20 | 0.00 | 683.12 |
| Block3 | 297.44 | 297.44 | 0.00 | 85.68 | 18.94 | 192.82 | 297.44 | 0.000000 | 455.15 | 157.71 | 0.00 |
| Block4 | 1345.8 | 754.75 | 591.01 | 539.03 | 186.79 | 28.93 | 754.75 | 0.000000 | 754.72 | 0.00 | 0.03 |
| Block5 | 2024.6 | 481.85 | 1542.8 | 334.29 | 147.54 | 0.01 | 481.85 | 0.000000 | 481.83 | 0.00 | 0.01 |
| MPC_GeLU_mux | 8.74 | 8.74 | 0.00 | 0.00 | 0.00 | 8.74 | 8.74 | 0.000000 | 0.00 | 0.00 | 8.74 |
| MPC_LN_pre_FFN1 | 1.78 | 1.78 | 0.00 | 0.00 | 0.00 | 1.78 | 1.78 | 0.000000 | 0.00 | 0.00 | 1.78 |
| MPC_LN_pre_QKV | 1.46 | 1.46 | 0.00 | 0.00 | 0.00 | 1.46 | 1.46 | 0.000000 | 0.00 | 0.00 | 1.46 |
| Head(MPC) | 14.56 | 14.56 | 0.00 | 0.00 | 0.00 | 14.56 | 14.56 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 1565.1 | 418.48 | 1146.6 | 235.02 | 153.97 | 29.49 | 418.48 | 0.000000 | 418.47 | 0.00 | 0.00 |
| Block2 | 2208.5 | 1577.4 | 631.12 | 715.32 | 212.93 | 649.18 | 1577.4 | 0.000000 | 946.31 | 0.00 | 631.12 |
| Block3 | 298.06 | 298.06 | 0.00 | 84.74 | 18.92 | 194.41 | 298.06 | 0.000000 | 454.23 | 156.16 | 0.00 |
| Block4 | 1314.0 | 725.35 | 588.69 | 512.21 | 184.36 | 28.79 | 725.35 | -0.000000 | 725.32 | 0.00 | 0.03 |
| Block5 | 1409.2 | 407.81 | 1001.3 | 327.54 | 80.27 | 0.00 | 407.81 | 0.000000 | 408.05 | 0.24 | 0.00 |
| MPC_GeLU_mux | 8.78 | 8.78 | 0.00 | 0.00 | 0.00 | 8.78 | 8.78 | 0.000000 | 0.00 | 0.00 | 8.78 |
| MPC_LN_pre_FFN1 | 1.48 | 1.48 | 0.00 | 0.00 | 0.00 | 1.48 | 1.48 | 0.000000 | 0.00 | 0.00 | 1.48 |
| MPC_LN_pre_QKV | 1.43 | 1.43 | 0.00 | 0.00 | 0.00 | 1.43 | 1.43 | 0.000000 | 0.00 | 0.00 | 1.43 |
| Head(MPC) | 14.00 | 14.00 | 0.00 | 0.00 | 0.00 | 14.00 | 14.00 | 0.000000 | 0.00 | 0.00 | 0.00 |

## Forward-Boundary 逐 Step 误差
这里使用 `propagated_step_error_stats.csv/step_error_by_step_propagated.csv`，只统计会传入下一步的 forward-boundary 张量；内部诊断 probe（例如 Block2 的 `Q_row_0`）不会进入本表。
| variant | step | domain | worst RMSE layer/name | RMSE | max_abs | rel RMSE/plain RMS | min corr | min corr layer/name |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| heopt_deg4 | step1 | MPC | L2/L2_step1_OUT_x_flat_avg.txt | 16654.7 | 65538.1 | 9145.3 | -0.108612 | L9/L9_step1_OUT_sigma_inv__or_sigma_.txt |
| heopt_deg4 | step2 | HE Block2 | L7/L7_step2_OUT_LNpart2_residual.txt | 12894.6 | 7101547.1 | 18947.8 | -0.003458 | L7/L7_step2_OUT_LNpart2_residual.txt |
| heopt_deg4 | step3 | Hybrid Block3 (MPC+HE) | L8/L8_step3_OUT_softmax_qk_.txt | 0.047678 | 1.000000 | 1.078494 | 0.015640 | L4/L4_step3_OUT_softmax_qk_.txt |
| heopt_deg4 | step4 | HE Block4 | L6/L6_step4_OUT_sigma_flat.txt | 4536.5 | 65534.3 | 5548.1 | -0.097479 | L9/L9_step4_OUT_sigma_flat.txt |
| heopt_deg4 | step5 | MPC | L4/L4_step5_OUT_x_flat_avg.txt | 3112.6 | 65523.7 | 2699.1 | -0.109151 | L3/L3_step5_OUT_sigma_flat.txt |
| heopt_deg4 | step6 | HE Block5 | L5/L5_step6_OUT_x_array.txt | 16097.4 | 65539.2 | 8709.1 | -0.021315 | L3/L3_step6_OUT_ffn_residual.txt |
| heopt_deg4 | step7 | MPC | L2/L2_step7_OUT_post_gelu.txt | 11274.6 | 65535.1 | 47363.0 | -0.006277 | L8/L8_step7_OUT_post_gelu.txt |
| heopt_deg4 | step8 | HE Block1 bridge | L1/L1_step8_OUT_x_flat_avg.txt | 23566.3 | 65538.1 | 7086.1 | -0.114480 | L5/L5_step8_OUT_sigma_flat.txt |
| heopt_deg4 | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.665634 | 2.836840 | 1.116229 | 0.333174 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| heopt_deg4 | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.645767 | 2.331378 | 0.352554 | 0.940554 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| heopt_deg4 | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.356346 | 1.252590 | 0.520398 | 0.854011 | L12/head_step4_OUT_h100__post_tanh_.txt |
| heopt_deg4 | logits | MPC head | L13/final_logits_alice.txt | 1.301818 | 1.429241 | 0.338174 | 1.000000 | L13/final_logits_alice.txt |
| heopt_layerwise | step1 | MPC | L11/L11_step1_OUT_x_flat_avg.txt | 0.195371 | 112.146222 | 0.107280 | 0.957572 | L9/L9_step1_OUT_x_flat_avg.txt |
| heopt_layerwise | step2 | HE Block2 | L10/L10_step2_OUT_LNpart2_residual.txt | 0.187026 | 7.370754 | 0.274823 | 0.908003 | L11/L11_step2_OUT_packed_V.txt |
| heopt_layerwise | step3 | Hybrid Block3 (MPC+HE) | L4/L4_step3_OUT_softmax_qk_.txt | 0.012554 | 0.984549 | 0.283970 | 0.886449 | L11/L11_step3_OUT_softmax_qk_.txt |
| heopt_layerwise | step4 | HE Block4 | L10/L10_step4_OUT_x_flat_avg.txt | 0.230720 | 8.058258 | 0.282168 | 0.934639 | L10/L10_step4_OUT_x_flat_avg.txt |
| heopt_layerwise | step5 | MPC | L10/L10_step5_OUT_x_flat_avg.txt | 0.166563 | 8.058258 | 0.144437 | 0.934639 | L10/L10_step5_OUT_x_flat_avg.txt |
| heopt_layerwise | step6 | HE Block5 | L10/L10_step6_OUT_x_array.txt | 0.230066 | 20.069118 | 0.124471 | 0.927871 | L9/L9_step6_OUT_ffn_residual.txt |
| heopt_layerwise | step7 | MPC | L10/L10_step7_OUT_post_gelu.txt | 0.064690 | 14.246098 | 0.271755 | 0.880838 | L11/L11_step7_OUT_post_gelu.txt |
| heopt_layerwise | step8 | HE Block1 bridge | L10/L10_step8_OUT_sigma_flat.txt | 0.371204 | 195.269282 | 0.111616 | 0.957572 | L8/L8_step8_OUT_x_flat_avg.txt |
| heopt_layerwise | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.282558 | 1.170152 | 0.473833 | 0.892610 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| heopt_layerwise | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.577603 | 3.272957 | 0.315340 | 0.982759 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| heopt_layerwise | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.144371 | 0.729109 | 0.210836 | 0.977746 | L12/head_step4_OUT_h100__post_tanh_.txt |
| heopt_layerwise | logits | MPC head | L13/final_logits_alice.txt | 0.588064 | 0.643038 | 0.152762 | 1.000000 | L13/final_logits_alice.txt |
| legacy_deg4 | step1 | MPC | L11/L11_step1_OUT_x_flat_avg.txt | 0.030883 | 30.031354 | 0.016958 | 0.999628 | L9/L9_step1_OUT_x_flat_avg.txt |
| legacy_deg4 | step2 | HE Block2 | L10/L10_step2_OUT_LNpart2_residual.txt | 0.019312 | 0.970509 | 0.028378 | 0.999079 | L11/L11_step2_OUT_packed_V.txt |
| legacy_deg4 | step3 | Hybrid Block3 (MPC+HE) | L10/L10_step3_OUT_softmax_qk_.txt | 0.001544 | 0.140667 | 0.034927 | 0.998778 | L11/L11_step3_OUT_softmax_qk_.txt |
| legacy_deg4 | step4 | HE Block4 | L9/L9_step4_OUT_x_flat_avg.txt | 0.023486 | 1.037530 | 0.028723 | 0.999321 | L10/L10_step4_OUT_sigma_flat.txt |
| legacy_deg4 | step5 | MPC | L9/L9_step5_OUT_x_flat_avg.txt | 0.017248 | 1.037530 | 0.014957 | 0.999378 | L10/L10_step5_OUT_x_flat_avg.txt |
| legacy_deg4 | step6 | HE Block5 | L10/L10_step6_OUT_x_array.txt | 0.026036 | 3.750371 | 0.014086 | 0.999422 | L10/L10_step6_OUT_ffn_residual.txt |
| legacy_deg4 | step7 | MPC | L10/L10_step7_OUT_post_gelu.txt | 0.006954 | 3.750371 | 0.029211 | 0.998735 | L8/L8_step7_OUT_post_gelu.txt |
| legacy_deg4 | step8 | HE Block1 bridge | L10/L10_step8_OUT_sigma_flat.txt | 0.073769 | 55.347407 | 0.022181 | 0.999617 | L11/L11_step8_OUT_x_flat_avg.txt |
| legacy_deg4 | head_step1 | MPC head | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt | 0.020249 | 0.068744 | 0.033957 | 0.999423 | L12/head_step1_OUT_h12__post_final_LN__CLS_row.txt |
| legacy_deg4 | head_step3 | MPC head | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt | 0.136468 | 0.770710 | 0.074504 | 0.999531 | L12/head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt |
| legacy_deg4 | head_step4 | MPC head | L12/head_step4_OUT_h100__post_tanh_.txt | 0.020574 | 0.211836 | 0.030046 | 0.999598 | L12/head_step4_OUT_h100__post_tanh_.txt |
| legacy_deg4 | logits | MPC head | L13/final_logits_alice.txt | 0.037354 | 0.038112 | 0.009703 | 1.000000 | L13/final_logits_alice.txt |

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
| heopt_deg4 | 0 | step8_next_sigma | 0.047600 | 1.217481 | 0.027740 | 1.217481 | 0.008324 | 0.000456 |
| heopt_deg4 | 1 | step8_next_sigma | 43026.7 | 65538.7 | 37831.3 | 65538.1 | 18940.7 | 0.009692 |
| heopt_deg4 | 2 | step8_next_sigma | 42198.3 | 5326418.7 | 28911.2 | 65535.8 | 15459.2 | 39192.5 |
| heopt_deg4 | 3 | step8_next_sigma | 35425.8 | 4156212.9 | 3613.6 | 64300.8 | 1607.3 | 19333.9 |
| heopt_deg4 | 4 | step8_next_sigma | 43208.9 | 1995242.0 | 37821.4 | 65534.3 | 18908.5 | 7221.4 |
| heopt_deg4 | 5 | step8_next_sigma | 42326.3 | 2892667.6 | 35786.0 | 65535.8 | 18924.2 | 16650.1 |
| heopt_deg4 | 6 | step8_next_sigma | 42119.1 | 1796204.5 | 37887.2 | 65536.1 | 12626.8 | 12463.6 |
| heopt_deg4 | 7 | step8_next_sigma | 44441.4 | 7101547.1 | 15180.4 | 65461.7 | 7069.5 | 31644.6 |
| heopt_deg4 | 8 | step2_lnpart2_residual | 4789.4 | 879066.7 | 18.154762 | 2988.3 | 6.059687 | 4789.4 |
| heopt_deg4 | 9 | step8_next_sigma | 118.368650 | 1149.8 | 4.323321 | 583.810730 | 0.279650 | 1.077113 |
| heopt_deg4 | 10 | step8_next_sigma | 225.607983 | 1210.4 | 7.462471 | 928.225369 | 0.506434 | 1.003270 |
| heopt_deg4 | 11 | step8_layer_out | 1.163124 | 33.727691 | 1.163124 | 33.727691 | 0.231880 | 0.976748 |
| heopt_layerwise | 0 | step8_next_sigma | 0.087344 | 1.707594 | 0.078161 | 1.707594 | 0.036851 | 0.000456 |
| heopt_layerwise | 1 | step8_next_sigma | 0.142744 | 4.083347 | 0.113627 | 4.083347 | 0.040656 | 0.030772 |
| heopt_layerwise | 2 | step8_next_sigma | 0.213946 | 2.991836 | 0.110772 | 2.991836 | 0.035392 | 0.052178 |
| heopt_layerwise | 3 | step8_layer_out | 0.148548 | 2.409751 | 0.148548 | 2.409751 | 0.045631 | 0.059735 |
| heopt_layerwise | 4 | step8_next_sigma | 0.976473 | 16.570447 | 0.236592 | 16.570447 | 0.065113 | 0.084832 |
| heopt_layerwise | 5 | step6_ffn1_input | 0.247632 | 2.496560 | 0.229321 | 2.339152 | 0.058692 | 0.145548 |
| heopt_layerwise | 6 | step8_layer_out | 0.252611 | 3.547831 | 0.252611 | 3.547831 | 0.064793 | 0.166959 |
| heopt_layerwise | 7 | step8_layer_out | 0.306519 | 6.511740 | 0.306519 | 6.511740 | 0.076264 | 0.189334 |
| heopt_layerwise | 8 | step8_layer_out | 0.352791 | 12.116928 | 0.352791 | 12.116928 | 0.083747 | 0.231367 |
| heopt_layerwise | 9 | step8_next_sigma | 10.976750 | 120.084341 | 0.428218 | 29.258728 | 0.068718 | 0.276874 |
| heopt_layerwise | 10 | step8_next_sigma | 18.715942 | 195.269282 | 0.526889 | 112.146222 | 0.067107 | 0.295479 |
| heopt_layerwise | 11 | step4_attn_out | 0.386280 | 11.681688 | 0.368846 | 11.681688 | 0.099672 | 0.314563 |
| legacy_deg4 | 0 | step8_next_sigma | 0.034000 | 0.403440 | 0.018848 | 0.403440 | 0.005792 | 0.000457 |
| legacy_deg4 | 1 | step8_next_sigma | 0.026002 | 0.625642 | 0.020216 | 0.625642 | 0.005713 | 0.006563 |
| legacy_deg4 | 2 | step8_next_sigma | 0.055064 | 0.969712 | 0.018603 | 0.969712 | 0.004279 | 0.009408 |
| legacy_deg4 | 3 | step8_next_sigma | 0.047946 | 0.708675 | 0.022441 | 0.708675 | 0.005397 | 0.009856 |
| legacy_deg4 | 4 | step8_next_sigma | 0.070998 | 1.113269 | 0.023750 | 1.113269 | 0.006293 | 0.012778 |
| legacy_deg4 | 5 | step8_next_sigma | 0.031891 | 0.661734 | 0.024954 | 0.661734 | 0.006125 | 0.014961 |
| legacy_deg4 | 6 | step6_ffn1_input | 0.027950 | 0.323297 | 0.026779 | 0.323297 | 0.006536 | 0.017998 |
| legacy_deg4 | 7 | step8_layer_out | 0.030115 | 0.658602 | 0.030115 | 0.658602 | 0.007335 | 0.020213 |
| legacy_deg4 | 8 | step8_next_sigma | 0.045930 | 1.403305 | 0.033450 | 1.403305 | 0.007968 | 0.023517 |
| legacy_deg4 | 9 | step8_next_sigma | 1.915993 | 17.704765 | 0.073804 | 11.435237 | 0.007508 | 0.027957 |
| legacy_deg4 | 10 | step8_next_sigma | 5.296968 | 55.347407 | 0.108569 | 30.031354 | 0.009162 | 0.028879 |
| legacy_deg4 | 11 | step4_attn_out | 0.038192 | 0.931455 | 0.035715 | 0.800606 | 0.009443 | 0.030888 |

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