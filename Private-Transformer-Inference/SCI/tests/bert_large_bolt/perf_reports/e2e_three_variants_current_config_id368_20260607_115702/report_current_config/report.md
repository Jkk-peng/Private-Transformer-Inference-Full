# 三配置真实权重端到端性能与正确性报告

- run root: `/Users/jintaoxie/Desktop/研究生/研究生三年级/研究/论文投稿/code/Private-Transformer-Inference/SCI/tests/bert_large_bolt/perf_reports/e2e_three_variants_current_config_id368_20260607_115702`
- scope: MRPC real weights/input, 12 encoder layers + MPC classifier head
- variants: 优化前 BLB HE 图、HE 图优化(Block4 V=24 + fused/direct Wo BSGS)、HE 图优化(Block4 V=24 + fused/direct Wo BSGS) + layerwise GELU degree
- correctness plaintext reference: `plain_deg4/plain_layerwise`
- step-error trace reference: `unknown; see variant compare/summary.json`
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
| 优化前 BLB HE 图 + degree4 | nan | 0.00 | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | nan GiB | None/None/None | nan | nan | nan | nan |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | nan | 0.00 | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | nan GiB | None/None/None | nan | nan | nan | nan |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | nan | 0.00 | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | nan GiB | None/None/None | nan | nan | nan | nan |

### Raw Timer 诊断
下表展示旧口径 raw nested/max-party timer 与互斥归因之间的差异。`raw overcount vs online` 只用于诊断，不参与端到端加速结论。
| variant | online driver wall | raw conversion timer | raw HE core timer | raw MPC timer | raw conversion+HE+MPC | raw overcount vs online | scaled-out nested timer | untracked assigned to MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | 0.00 | 0.00 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | 0.00 | 0.00 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | nan | 0.00 | 0.00 | 0.00 | 0.00 | nan | 0.00 | 0.00 |

## 优化比例
| comparison | metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | one_shot_total_s | nan | nan | nanx | nan% |
| HE 图优化 vs 优化前 | online_driver_wall_s | nan | nan | nanx | nan% |
| HE 图优化 vs 优化前 | offline_reusable_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | max_party_rss_gib | nan | nan | nanx | nan% |
| HE 图优化 vs 优化前 | rmse_vs_matching_plain | nan | nan | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | one_shot_total_s | nan | nan | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | online_driver_wall_s | nan | nan | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | offline_reusable_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | max_party_rss_gib | nan | nan | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | rmse_vs_matching_plain | nan | nan | nanx | nan% |
| degree 优化增量 vs HE 图优化 | one_shot_total_s | nan | nan | nanx | nan% |
| degree 优化增量 vs HE 图优化 | online_driver_wall_s | nan | nan | nanx | nan% |
| degree 优化增量 vs HE 图优化 | offline_reusable_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | max_party_rss_gib | nan | nan | nanx | nan% |
| degree 优化增量 vs HE 图优化 | rmse_vs_matching_plain | nan | nan | nanx | nan% |

### Raw Timer 诊断优化比例
这些 raw 指标只用于解释原始 timer scope 内部变化；主结论以互斥 `conversion_total_s/he_core_online_s/mpc_online_s` 和 `online_driver_wall_s` 为准。
| comparison | raw diagnostic metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | raw_conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | raw_he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | raw_mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | raw_diagnostic_timer_sum_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图优化 vs 优化前 | raw_timer_overcount_vs_online_s | nan | nan | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | raw_conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | raw_he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | raw_mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | raw_diagnostic_timer_sum_s | 0.0000 | 0.0000 | nanx | nan% |
| HE 图+degree 优化 vs 优化前 | raw_timer_overcount_vs_online_s | nan | nan | nanx | nan% |
| degree 优化增量 vs HE 图优化 | raw_conversion_total_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | raw_he_core_online_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | raw_mpc_online_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | raw_diagnostic_timer_sum_s | 0.0000 | 0.0000 | nanx | nan% |
| degree 优化增量 vs HE 图优化 | raw_timer_overcount_vs_online_s | nan | nan | nanx | nan% |

## HE 复杂操作数量与 BLB 论文/原始测试口径对比
复杂操作统计只覆盖 HE 侧重操作：rotation、ct*ct、ct*pt、ct/plain multiply+rescale chain、coefficient mask、rescale。加法、明文 encode、metadata-only mod-switch 不计入。
下面第一张表是完整 12 层 HE pipeline 总量；`/layer` 是除以 12 后的单层平均。它包含 QKV、QK、softmax exp、softmax*V/Wo、FFN1、GeLU、FFN2、下一层 Block1 LN 等，不等同于论文中单个核心 kernel 的复杂度。
| variant | rot total | rot/layer | ct*ct total | ct*ct/layer | ct*pt total | ct*pt/layer | cmul+rescale total | masks total | rescale est total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_deg4 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| heopt_deg4 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| heopt_layerwise | nan | nan | nan | nan | nan | nan | nan | nan | nan |

### 按 Step 的单层平均复杂操作
| variant | step | operation | rot/layer | ct*ct/layer | ct*pt/layer | cmul+rescale/layer | masks/layer | rescale est/layer |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |

### Paper 指标推导方法
paper 指标来自 BLB 论文 Table 5 的 BLB 列：`USENIX Security 2025 BLB paper, Table 5: https://www.usenix.org/system/files/usenixsecurity25-xu-tianshi.pdf`。这里只取论文明确列出的两个核心 ct-ct kernel：`Q_h K_h^T` 对应本报告的 `QK matmulcc`，`Softmax x V_h` 对应 `softmax*V matmulcc`。
论文 Table 5 中 `Rot.` 直接映射为本报告的 `num_rot`；`CMult.` 是 ciphertext-ciphertext multiplication，映射为 `num_ct_ct`。因此 paper 单层指标为：QK `Rot=640, ct*ct=1024`；softmax*V `Rot=1056, ct*ct=2048`。
注意：论文 Table 5 没有给 `num_cmul_rescale_chain`、`ct*pt`、coefficient mask、rescale、完整 pipeline 总量，也没有给原始代码 instrumentation 中额外 layout/mask/reduction rotation 的细分。因此这些字段不能标为 paper 指标。

### 核心 Kernel 三口径对比
`code` 口径来自原始 BLB 性能测试代码输出的单层 kernel 计数：`/var/tmp/root-home/CKKS-MPC/cc/CKKS-MPC-main/SCI/tests/bert_large_bolt/perf_compare_reports/cc_original_perf_fixedpath_20260519_195354/correct_perf_report/he_kernel_events.csv`。它与当前 instrumentation 更可比；其中 ct*ct 与论文一致，但 rotation 高于论文理论表，因为实现计数还包含 layout、mask、reduction 等 CKKS 具体步骤。
| variant | kernel | paper rot | code rot | current rot/layer | current/paper rot | current/code rot | paper ct*ct | code ct*ct | current ct*ct/layer | current/paper ct*ct | current/code ct*ct | code cmul-chain | current cmul-chain/layer | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| legacy_deg4 | QK matmulcc | 640.0 | 1006.0 | nan | nanx | nanx | 1024.0 | 1024.0 | nan | nanx | nanx | 759.0 | nan | ct*ct 与论文和原始代码一致；rotation 与原始代码一致但高于论文理论值，因为代码 instrumentation 还计入实现层的 layout/mask/reduction rotations。 |
| legacy_deg4 | softmax*V matmulcc | 1056.0 | 1342.0 | nan | nanx | nanx | 2048.0 | 2048.0 | nan | nanx | nanx | 520.0 | nan | ct*ct 与论文和原始代码一致；rotation 与原始代码一致但高于论文理论值，因为代码 instrumentation 还计入实现层的 layout/mask/reduction rotations。 |
| heopt_deg4 | QK matmulcc | 640.0 | 1006.0 | nan | nanx | nanx | 1024.0 | 1024.0 | nan | nanx | nanx | 759.0 | nan | HE-opt 使用 N=16384/slots=8192，逻辑矩阵跨更多 ciphertext 分片；QK ct*ct 相对论文/原始代码从 1024 增至 2048，rotation 相对原始代码约 1.25x。 |
| heopt_deg4 | softmax*V matmulcc | 1056.0 | 1342.0 | nan | nanx | nanx | 2048.0 | 2048.0 | nan | nanx | nanx | 520.0 | nan | HE-opt 使用 N=16384/slots=8192 且融合 direct Wo；softmax*V raw ct*ct 相对论文/原始代码从 2048 增至 4096，旧 diag->col/Wo 步骤被并入优化 kernel。 |
| heopt_layerwise | QK matmulcc | 640.0 | 1006.0 | nan | nanx | nanx | 1024.0 | 1024.0 | nan | nanx | nanx | 759.0 | nan | HE-opt 使用 N=16384/slots=8192，逻辑矩阵跨更多 ciphertext 分片；QK ct*ct 相对论文/原始代码从 1024 增至 2048，rotation 相对原始代码约 1.25x。 |
| heopt_layerwise | softmax*V matmulcc | 1056.0 | 1342.0 | nan | nanx | nanx | 2048.0 | 2048.0 | nan | nanx | nanx | 520.0 | nan | HE-opt 使用 N=16384/slots=8192 且融合 direct Wo；softmax*V raw ct*ct 相对论文/原始代码从 2048 增至 4096，旧 diag->col/Wo 步骤被并入优化 kernel。 |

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
| Head(MPC) | nan | nan | 0.00 | 0.00 | 0.00 | nan | nan | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head(MPC) | nan | nan | 0.00 | 0.00 | 0.00 | nan | nan | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree
| block | one-shot block total | online block wall | reusable offline timer | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head(MPC) | nan | nan | 0.00 | 0.00 | 0.00 | nan | nan | 0.000000 | 0.00 | 0.00 | 0.00 |

## Forward-Boundary 逐 Step 误差
这里使用 `propagated_step_error_stats.csv/step_error_by_step_propagated.csv`，只统计会传入下一步的 forward-boundary 张量；内部诊断 probe（例如 Block2 的 `Q_row_0`）不会进入本表。
| variant | step | domain | worst RMSE layer/name | RMSE | max_abs | rel RMSE/plain RMS | min corr | min corr layer/name |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |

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

## 转换位宽/scale 摘要
完整事件见 `conversion_width_events.csv`，聚合见 `conversion_width_summary.csv`。下表只展示 heopt+degree 中主要转换 payload。
| variant | direction | block | payload | count | ell | ext/encode | s_in | s_fft | s_out |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |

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