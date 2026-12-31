# 三配置真实权重端到端性能与正确性报告

- run root: `/workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt/perf_reports/e2e_perf_grouped_ids_403_404_405_full_64t_20260612_031806/id404_three_variants`
- scope: MRPC real weights/input, 12 encoder layers + MPC classifier head
- variants: 优化前 BLB HE 图、HE 图优化(Block4 V=24 + fused/direct Wo BSGS)、HE 图优化(Block4 V=24 + fused/direct Wo BSGS) + layerwise GELU degree
- thread/config highlights: CPU=64, HE=64, MPC=64, Alice OMP=64, Bob OMP=64.
- head/pooler tanh: formal runs use secure Chebyshev polynomial `BLB_HEAD_TANH_POLY=1`, clip `10`, degree `31`, coefficient scale `20`, head `(ell,s)=(30,13)`. The diagnostic `BLB_HEAD_TANH_REVEAL_ORACLE` is not enabled in this report.
- measurement mode: `BLB_CKKS_DEBUG_DUMP=0`, `BLB_REVEAL_FFN2=0`, `RUN_COMPARE=0`. This is a performance-oriented run: per-layer reveal/dump is disabled, so debug I/O is not charged to online time. `RUN_COMPARE=1` only runs post-run comparison on dumped final logits/available traces and is not included in the reported HE/MPC online timers.
- v2.0 correctness guard: legacy Block3 uses the scale38 single-prime chain; both HE-opt variants use the Block1 safe/w38 bridge because the fast chain40/w20 bridge can wrap at the cross-layer FFN2 -> next-LN boundary on this input. This adds Block1 bridge cost but preserves correctness for the reported performance mode.
- graph-matched correctness reference: `plain_fixed_deg4/plain_fixed_layerwise`
- exact-model reference: `plain_real`，仅用于衡量安全 fixed/integer 图相对 real-valued exact GELU BERT 的模型/量化/近似误差；不用于判断 HE packing 或协议实现是否正确。
- step-error trace reference: `unknown; see variant compare/summary.json`
- 统一时间口径: `one-shot total = reusable offline timer + online driver wall`，表示一次不摊销推理从可复用 offline 准备到 online 安全推理完成的总耗时。
- online 口径: `online driver wall` 是安全推理 harness 的在线段墙钟时间，来自 12 层 loop + MPC head；旧报告中的 `program wall-clock` 实际就是这个 online 段，不能再当成 offline+online 总时间。
- offline 口径: `reusable offline wall` 只统计可解释为墙钟的 plaintext/mask/preprocess 等可复用准备工作；OpenMP 并行区内 reduction 得到的 plaintext encode 秒数是各线程 CPU-work 求和，单独列为 `plaintext encode CPU-sum diagnostic`，不参与 `one-shot total` 求和。
- online 互斥归因口径: 以 `online driver wall` 作为真实 online 墙钟；conversion/HE core 采用 Alice driver 顺序 timer，因为 Alice 是 HE 侧执行者并按 driver 顺序记录 scope。未显式覆盖的 pack/send/recv/wait/control-flow 统一归入 `MPC/protocol residual`，因此主表中 `conversion + HE core + MPC` 严格等于 `online driver wall`。
- raw timer 诊断口径: `raw_*` 字段保留 per-phase max(Alice,Bob)、min-party active 和 wait-skew proxy，用于定位哪一方等待或哪一个 scope 嵌套；raw 字段不能与主 online 字段混加，也不能直接作为端到端加速分母。
- conversion 拆分: 主表的 conversion 只包含 MPC->CKKS 与 CKKS->MPC 协议桥；conversion I/O/pack、local reconstruct 和协议调度等待作为 MPC/protocol residual。`active_minparty` 只是双方重叠执行下界，`sync_wait_proxy=max-party-min-party` 只是等待/不同步诊断。
- 统计修复: `L*_step2_OUT_qkv_0___Q_row_0_.txt` 是 Block2 内部 Q-row probe，不是 forward-boundary 输出；本报告的逐 step 传播误差不再让它代表 step2。`head_step1_OUT_h12__post_final_LN__CLS_row.txt` 若实际 dump 为 128x768 全量张量，误差统计只取 pooler 真正消费的 CLS 768 维，避免用全 token 平均值低估 head/pooler 前误差。graph correctness 默认使用 `plain_fixed_deg4/plain_fixed_layerwise`，同时保留 `plain_real` exact-model 误差，避免把 fixed 安全图和 real 浮点图直接相减。
- head/pooler 正确性修复: 默认 head tanh 使用安全限幅后的 Chebyshev 路径：先把 pooler h99 夹到 `[-10,10]`，再做多项式近似。最近一次诊断显示 layerwise 的 h99 可到约 `22`，无界 Chebyshev 会区间外外推并把 h100/logits 放大到百万级；legacy tanh 虽然有界，但在小值区间也会给出错误符号/幅度。clipped Chebyshev 保持 tanh 输出有界，同时覆盖观测到的 h99 超范围情况。

## 总览
| variant | one-shot total = offline + online | reusable offline wall | plaintext encode CPU-sum diagnostic | online driver wall | conversion protocol(Alice driver) | HE core(Alice driver) | MPC/protocol residual | phase sum | residual | Max RSS/party | pred/graph/exact/label | RMSE graph | max graph | RMSE exact | max exact | comm GiB | rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 1607.6 | 345.33 | 2258.7 | 1262.3 | 622.15 | 334.10 | 306.02 | 1262.3 | 0.000000 | 47.87 GiB | 1/1/1/1 | 0.761199 | 0.808183 | 0.030666 | 0.030825 | 155.96 | 19928.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 1531.6 | 432.63 | 2013.3 | 1098.9 | 660.90 | 173.65 | 264.38 | 1098.9 | 0.000000 | 28.05 GiB | 1/1/1/1 | 0.691990 | 0.740063 | 0.100133 | 0.101306 | 157.82 | 19472.0 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 1490.8 | 429.05 | 1569.3 | 1061.8 | 654.99 | 153.83 | 252.95 | 1061.8 | 0.000000 | 29.45 GiB | 1/1/1/1 | 0.994150 | 1.109814 | 1.911794 | 2.029485 | 157.38 | 18922.0 |

### 一致性校验
下表是本报告采用的可加口径校验：`offline + online = one-shot total`，且 `conversion + HE core + MPC = online driver wall`。residual 只应为 0 或浮点舍入误差。
| variant | offline + online | one-shot total | one-shot residual | conversion + HE + MPC | online driver wall | online residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 1607.6 | 1607.6 | 0.000000000 | 1262.3 | 1262.3 | 0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 1531.6 | 1531.6 | 0.000000000 | 1098.9 | 1098.9 | 0.000000000 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 1490.8 | 1490.8 | 0.000000000 | 1061.8 | 1061.8 | 0.000000000 |

### Raw Timer 诊断
下表展示旧口径 raw nested/max-party timer 与互斥归因之间的差异。`raw overcount vs online` 只用于诊断，不参与端到端加速结论。
| variant | online driver wall | raw conversion protocol wall | raw conversion I/O/pack | raw HE core timer | raw MPC timer | raw conversion+HE+MPC | raw overcount vs online | scaled-out nested timer | untracked assigned to MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前 BLB HE 图 + degree4 | 1262.3 | 652.32 | 434.19 | 334.10 | 277.53 | 1698.1 | 435.87 | 2343.6 | 41.65 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4 | 1098.9 | 678.13 | 234.05 | 173.65 | 272.08 | 1357.9 | 258.98 | 2099.5 | 28.26 |
| HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree | 1061.8 | 677.44 | 208.10 | 153.83 | 252.64 | 1292.0 | 230.24 | 1648.3 | 31.06 |

### Conversion 差异诊断
下表只比较两个 HE-opt 变体。它用于回答 layerwise conversion 为什么可能比 degree4 大：若差异集中在 Block2 的 MPC->HE，而 Block2 两个变体使用相同 N、slot、模数链和 LN2 x/sigma 转换形状，则该差异不是 layerwise degree 引入了额外转换，而是 conversion 协议/OT/runtime skew。
| block | heopt degree4 conversion | heopt layerwise conversion | layerwise - degree4 | MPC->HE delta | HE->MPC delta | HE core delta | MPC residual delta | diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Block1 | 78.20 | 75.14 | -3.06 | -2.17 | -0.89 | -0.63 | 0.77 | No layerwise-degree-specific conversion should be introduced in this block; inspect MPC->HE/HE->MPC deltas if nonzero. |
| Block2 | 122.57 | 122.77 | 0.20 | 0.84 | -0.64 | -0.61 | 2.40 | Block2 LN2 x/sigma MPC->CKKS uses the same N=16384, slot count, exact ring-to-field and CRT limb shape in both HE-opt variants; a positive delta here is protocol/OT/runtime skew, not extra layerwise-degree HE work. |
| Block3 | 57.49 | 51.58 | -5.91 | -1.64 | -4.27 | -1.01 | -8.67 | No layerwise-degree-specific conversion should be introduced in this block; inspect MPC->HE/HE->MPC deltas if nonzero. |
| Block4 | 143.77 | 127.77 | -16.00 | -12.22 | -3.78 | -1.68 | -4.66 | No layerwise-degree-specific conversion should be introduced in this block; inspect MPC->HE/HE->MPC deltas if nonzero. |
| Block5 | 258.87 | 277.73 | 18.87 | -5.52 | 24.39 | -15.89 | -1.00 | Block5 is where layerwise GeLU degree changes the HE graph; conversion should stay close unless different payload scales or runtime skew dominate. |

当前 conversion 的主要优化点：
- `MPC->CKKS exact ring-to-field` 在每个 CRT limb 上都需要把 `MSB` 和 `wrap` 的 BoolArray 转成 `Z_p` share；这部分由 OT/KKOT 主导，N 变小、slot 减半并不会自动保证 conversion 减半。
- 代码已将 `blb_bool_to_field_share` 的 per-element message allocation 改为连续内存，去掉大量 20 万级 `new/delete` allocator 抖动；这不改变协议结果，也不增加 HE/MPC 计算图。
- 后续可继续验证的 online conversion 优化是：为 `kkot[0]`/IKNP 打开足够的 reusable OT precompute，或重写 boolean-to-field 为跨 limb batched 协议。前者把成本转入 reusable offline，后者可能减少总协议量但需要单独正确性证明。

### HE 线程利用率
下表来自运行日志中的 `[BLB HE THREADS]` 行。`max any threads=64` 表示该 component 至少有一个 HE parallel region 使用 64 线程；小于 64 通常不是环境限制，而是独立 work item 数本身不足。
| variant | component | events | layers | max any threads | max work_items | num_cts/out_cts | product segments | thread fields | diagnosis |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| heopt_deg4 | block1_ffn2_col_bsgs | 12 | 12 | 64 | 0 | 0/12 | 16 | `baby_threads=64; final_reduce_threads=12; final_threads=48; product_threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block2_mhp_all_plain_pack | 24 | 12 | 64 | 512 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block2_qk_bsgs_prep | 12 | 12 | 64 | 0 | 0/0 | 0 | `k_baby_threads=64; q_giant_threads=64; q_mid_threads=16` | has 64-thread HE work in this component |
| heopt_deg4 | block2_qkv_plain_pack | 12 | 12 | 64 | 384 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block4_fused_diag_wo_bsgs | 12 | 12 | 64 | 0 | 0/0 | 16 | `baby_threads=64; final_reduce_threads=12; final_threads=48; product_reduce_threads=48; product_threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block4_softmax_v_mhp_all | 24 | 12 | 64 | 0 | 0/0 | 0 | `prep_threads=32; product_threads=64; threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block5_ffn1_col_bsgs | 12 | 12 | 64 | 0 | 0/24 | 16 | `baby_threads=64; final_reduce_threads=24; final_threads=64; product_reduce_threads=64; product_threads=64` | has 64-thread HE work in this component |
| heopt_deg4 | block5_gelu_poly_strict | 12 | 12 | 24 | 0 | 24/0 | 0 | `threads=24` | bounded by available independent work items |
| heopt_layerwise | block1_ffn2_col_bsgs | 12 | 12 | 64 | 0 | 0/12 | 16 | `baby_threads=64; final_reduce_threads=12; final_threads=48; product_threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block2_mhp_all_plain_pack | 24 | 12 | 64 | 512 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block2_qk_bsgs_prep | 12 | 12 | 64 | 0 | 0/0 | 0 | `k_baby_threads=64; q_giant_threads=64; q_mid_threads=16` | has 64-thread HE work in this component |
| heopt_layerwise | block2_qkv_plain_pack | 12 | 12 | 64 | 384 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block4_fused_diag_wo_bsgs | 12 | 12 | 64 | 0 | 0/0 | 16 | `baby_threads=64; final_reduce_threads=12; final_threads=48; product_reduce_threads=48; product_threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block4_softmax_v_mhp_all | 24 | 12 | 64 | 0 | 0/0 | 0 | `prep_threads=32; product_threads=64; threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block5_ffn1_col_bsgs | 12 | 12 | 64 | 0 | 0/48 | 16 | `baby_threads=64; final_reduce_threads=48; final_threads=64; product_reduce_threads=64; product_threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block5_gelu_degree1_strict | 11 | 11 | 64 | 96 | 48/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| heopt_layerwise | block5_gelu_poly_strict | 1 | 1 | 24 | 0 | 24/0 | 0 | `threads=24` | bounded by available independent work items |
| legacy_deg4 | block1_ffn2_col_bsgs | 12 | 12 | 64 | 0 | 0/12 | 16 | `baby_threads=64; final_reduce_threads=12; final_threads=48; product_threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block2_mhp_all_plain_pack | 24 | 12 | 64 | 512 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block2_qk_bsgs_prep | 12 | 12 | 64 | 0 | 0/0 | 0 | `k_baby_threads=64; q_giant_threads=64; q_mid_threads=8` | has 64-thread HE work in this component |
| legacy_deg4 | block2_qkv_plain_pack | 12 | 12 | 64 | 384 | 0/0 | 0 | `threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block4_diag_to_col | 12 | 12 | 64 | 0 | 0/6 | 0 | `threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block4_softmax_v_mhp_all | 24 | 12 | 64 | 0 | 0/0 | 0 | `prep_threads=16; product_threads=64; threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block4_wo_direct_bsgs | 12 | 12 | 64 | 0 | 0/6 | 16 | `baby_threads=64; final_reduce_threads=6; final_threads=48; product_reduce_threads=48; product_threads=64` | has 64-thread HE work in this component |
| legacy_deg4 | block5_ffn1_col_bsgs | 12 | 12 | 64 | 0 | 0/24 | 16 | `baby_threads=64; final_reduce_threads=24; final_threads=64; product_reduce_threads=64; product_threads=64` | has 64-thread HE work in this component |

## 优化比例
| comparison | metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | one_shot_total_s | 1607.6 | 1531.6 | 1.050x | 4.73% |
| HE 图优化 vs 优化前 | online_driver_wall_s | 1262.3 | 1098.9 | 1.149x | 12.94% |
| HE 图优化 vs 优化前 | offline_reusable_s | 345.3282 | 432.6338 | 0.798x | -25.28% |
| HE 图优化 vs 优化前 | plaintext_encode_cpu_sum_diagnostic | 2258.7 | 2013.3 | 1.122x | 10.86% |
| HE 图优化 vs 优化前 | conversion_total_s | 622.1465 | 660.8984 | 0.941x | -6.23% |
| HE 图优化 vs 优化前 | he_core_online_s | 334.1025 | 173.6462 | 1.924x | 48.03% |
| HE 图优化 vs 优化前 | mpc_online_s | 306.0205 | 264.3759 | 1.158x | 13.61% |
| HE 图优化 vs 优化前 | max_party_rss_gib | 47.8687 | 28.0527 | 1.706x | 41.40% |
| HE 图优化 vs 优化前 | rmse_vs_matching_plain | 0.7612 | 0.6920 | 1.100x | 9.09% |
| HE 图+degree 优化 vs 优化前 | one_shot_total_s | 1607.6 | 1490.8 | 1.078x | 7.26% |
| HE 图+degree 优化 vs 优化前 | online_driver_wall_s | 1262.3 | 1061.8 | 1.189x | 15.88% |
| HE 图+degree 优化 vs 优化前 | offline_reusable_s | 345.3282 | 429.0504 | 0.805x | -24.24% |
| HE 图+degree 优化 vs 优化前 | plaintext_encode_cpu_sum_diagnostic | 2258.7 | 1569.3 | 1.439x | 30.52% |
| HE 图+degree 优化 vs 优化前 | conversion_total_s | 622.1465 | 654.9872 | 0.950x | -5.28% |
| HE 图+degree 优化 vs 优化前 | he_core_online_s | 334.1025 | 153.8311 | 2.172x | 53.96% |
| HE 图+degree 优化 vs 优化前 | mpc_online_s | 306.0205 | 252.9519 | 1.210x | 17.34% |
| HE 图+degree 优化 vs 优化前 | max_party_rss_gib | 47.8687 | 29.4550 | 1.625x | 38.47% |
| HE 图+degree 优化 vs 优化前 | rmse_vs_matching_plain | 0.7612 | 0.9942 | 0.766x | -30.60% |
| degree 优化增量 vs HE 图优化 | one_shot_total_s | 1531.6 | 1490.8 | 1.027x | 2.66% |
| degree 优化增量 vs HE 图优化 | online_driver_wall_s | 1098.9 | 1061.8 | 1.035x | 3.38% |
| degree 优化增量 vs HE 图优化 | offline_reusable_s | 432.6338 | 429.0504 | 1.008x | 0.83% |
| degree 优化增量 vs HE 图优化 | plaintext_encode_cpu_sum_diagnostic | 2013.3 | 1569.3 | 1.283x | 22.06% |
| degree 优化增量 vs HE 图优化 | conversion_total_s | 660.8984 | 654.9872 | 1.009x | 0.89% |
| degree 优化增量 vs HE 图优化 | he_core_online_s | 173.6462 | 153.8311 | 1.129x | 11.41% |
| degree 优化增量 vs HE 图优化 | mpc_online_s | 264.3759 | 252.9519 | 1.045x | 4.32% |
| degree 优化增量 vs HE 图优化 | max_party_rss_gib | 28.0527 | 29.4550 | 0.952x | -5.00% |
| degree 优化增量 vs HE 图优化 | rmse_vs_matching_plain | 0.6920 | 0.9942 | 0.696x | -43.67% |

### Raw Timer 诊断优化比例
这些 raw 指标只用于解释原始 timer scope 内部变化；主结论以互斥 `conversion_total_s/he_core_online_s/mpc_online_s` 和 `online_driver_wall_s` 为准。
| comparison | raw diagnostic metric | before | after | speedup | reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| HE 图优化 vs 优化前 | raw_conversion_total_s | 652.3202 | 678.1280 | 0.962x | -3.96% |
| HE 图优化 vs 优化前 | raw_he_core_online_s | 334.1025 | 173.6462 | 1.924x | 48.03% |
| HE 图优化 vs 优化前 | raw_mpc_online_s | 277.5268 | 272.0829 | 1.020x | 1.96% |
| HE 图优化 vs 优化前 | raw_diagnostic_timer_sum_s | 1698.1 | 1357.9 | 1.251x | 20.04% |
| HE 图优化 vs 优化前 | raw_timer_overcount_vs_online_s | 435.8715 | 258.9843 | 1.683x | 40.58% |
| HE 图+degree 优化 vs 优化前 | raw_conversion_total_s | 652.3202 | 677.4447 | 0.963x | -3.85% |
| HE 图+degree 优化 vs 优化前 | raw_he_core_online_s | 334.1025 | 153.8311 | 2.172x | 53.96% |
| HE 图+degree 优化 vs 优化前 | raw_mpc_online_s | 277.5268 | 252.6403 | 1.099x | 8.97% |
| HE 图+degree 优化 vs 优化前 | raw_diagnostic_timer_sum_s | 1698.1 | 1292.0 | 1.314x | 23.92% |
| HE 图+degree 优化 vs 优化前 | raw_timer_overcount_vs_online_s | 435.8715 | 230.2441 | 1.893x | 47.18% |
| degree 优化增量 vs HE 图优化 | raw_conversion_total_s | 678.1280 | 677.4447 | 1.001x | 0.10% |
| degree 优化增量 vs HE 图优化 | raw_he_core_online_s | 173.6462 | 153.8311 | 1.129x | 11.41% |
| degree 优化增量 vs HE 图优化 | raw_mpc_online_s | 272.0829 | 252.6403 | 1.077x | 7.15% |
| degree 优化增量 vs HE 图优化 | raw_diagnostic_timer_sum_s | 1357.9 | 1292.0 | 1.051x | 4.85% |
| degree 优化增量 vs HE 图优化 | raw_timer_overcount_vs_online_s | 258.9843 | 230.2441 | 1.125x | 11.10% |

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
| block | one-shot block total | online block wall | reusable offline wall | plaintext encode CPU-sum diagnostic | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 138.65 | 138.65 | 0.00 | 1011.5 | 76.59 | 31.77 | 30.29 | 138.65 | 0.000000 | 1150.2 | 1011.5 | 0.00 |
| Block2 | 325.36 | 293.66 | 31.70 | 0.00 | 127.67 | 79.98 | 86.01 | 293.66 | 0.000000 | 261.95 | 0.00 | 31.71 |
| Block3 | 220.14 | 220.14 | 0.00 | 0.00 | 53.94 | 25.50 | 140.70 | 220.14 | 0.000000 | 305.23 | 85.09 | 0.00 |
| Block4 | 609.82 | 296.57 | 313.25 | 0.00 | 132.03 | 133.03 | 31.51 | 296.57 | 0.000000 | 296.52 | 0.00 | 0.05 |
| Block5 | 298.50 | 298.13 | 0.37 | 1247.2 | 231.92 | 63.83 | 2.39 | 298.13 | 0.000000 | 1545.1 | 1247.0 | 0.00 |
| MPC_GeLU_mux | 6.86 | 6.86 | 0.00 | 0.00 | 0.00 | 0.00 | 6.86 | 6.86 | 0.000000 | 0.00 | 0.00 | 6.86 |
| MPC_LN_pre_FFN1 | 1.54 | 1.54 | 0.00 | 0.00 | 0.00 | 0.00 | 1.54 | 1.54 | 0.000000 | 0.00 | 0.00 | 1.54 |
| MPC_LN_pre_QKV | 1.48 | 1.48 | 0.00 | 0.00 | 0.00 | 0.00 | 1.48 | 1.48 | 0.000000 | 0.00 | 0.00 | 1.48 |
| Head(MPC) | 5.23 | 5.23 | 0.00 | 0.00 | 0.00 | 0.00 | 5.23 | 5.23 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + degree4
| block | one-shot block total | online block wall | reusable offline wall | plaintext encode CPU-sum diagnostic | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 135.37 | 135.37 | 0.00 | 976.98 | 78.20 | 30.37 | 26.80 | 135.37 | 0.000000 | 1112.3 | 976.97 | 0.00 |
| Block2 | 230.18 | 211.03 | 19.15 | 0.00 | 122.57 | 33.55 | 54.90 | 211.03 | 0.000000 | 191.88 | 0.00 | 19.15 |
| Block3 | 213.14 | 213.14 | 0.00 | 0.00 | 57.49 | 23.75 | 131.90 | 213.14 | 0.000000 | 299.44 | 86.30 | 0.00 |
| Block4 | 639.80 | 233.10 | 406.70 | 0.00 | 143.77 | 54.52 | 34.81 | 233.10 | 0.000000 | 233.04 | 0.00 | 0.06 |
| Block5 | 299.08 | 292.29 | 6.78 | 1036.4 | 258.87 | 31.45 | 1.98 | 292.29 | 0.000000 | 1328.5 | 1036.3 | 0.00 |
| MPC_GeLU_mux | 6.16 | 6.16 | 0.00 | 0.00 | 0.00 | 0.00 | 6.16 | 6.16 | 0.000000 | 0.00 | 0.00 | 6.16 |
| MPC_LN_pre_FFN1 | 1.51 | 1.51 | 0.00 | 0.00 | 0.00 | 0.00 | 1.51 | 1.51 | 0.000000 | 0.00 | 0.00 | 1.51 |
| MPC_LN_pre_QKV | 1.37 | 1.37 | 0.00 | 0.00 | 0.00 | 0.00 | 1.37 | 1.37 | 0.000000 | 0.00 | 0.00 | 1.37 |
| Head(MPC) | 4.94 | 4.94 | 0.00 | 0.00 | 0.00 | 0.00 | 4.94 | 4.94 | 0.000000 | 0.00 | 0.00 | 0.00 |
### HE 图优化(Block4 V=24, fused/direct Wo BSGS) + layerwise degree
| block | one-shot block total | online block wall | reusable offline wall | plaintext encode CPU-sum diagnostic | conversion | HE core | MPC | phase sum | residual | raw timer sum | scaled out | untracked->MPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block1 | 132.45 | 132.45 | 0.00 | 955.65 | 75.14 | 29.74 | 27.57 | 132.45 | 0.000000 | 1088.1 | 955.64 | 0.00 |
| Block2 | 235.17 | 213.02 | 22.15 | 0.00 | 122.77 | 32.95 | 57.30 | 213.02 | 0.000000 | 190.86 | 0.00 | 22.16 |
| Block3 | 197.56 | 197.56 | 0.00 | 0.00 | 51.58 | 22.74 | 123.23 | 197.56 | 0.000000 | 276.66 | 79.10 | 0.00 |
| Block4 | 615.24 | 210.76 | 404.48 | 0.00 | 127.77 | 52.85 | 30.15 | 210.76 | 0.000000 | 210.71 | 0.00 | 0.05 |
| Block5 | 296.68 | 294.26 | 2.42 | 613.63 | 277.73 | 15.56 | 0.97 | 294.26 | 0.000000 | 907.81 | 613.55 | 0.00 |
| MPC_GeLU_mux | 6.06 | 6.06 | 0.00 | 0.00 | 0.00 | 0.00 | 6.06 | 6.06 | 0.000000 | 0.00 | 0.00 | 6.06 |
| MPC_LN_pre_FFN1 | 1.48 | 1.48 | 0.00 | 0.00 | 0.00 | 0.00 | 1.48 | 1.48 | 0.000000 | 0.00 | 0.00 | 1.48 |
| MPC_LN_pre_QKV | 1.31 | 1.31 | 0.00 | 0.00 | 0.00 | 0.00 | 1.31 | 1.31 | 0.000000 | 0.00 | 0.00 | 1.31 |
| Head(MPC) | 4.87 | 4.87 | 0.00 | 0.00 | 0.00 | 0.00 | 4.87 | 4.87 | 0.000000 | 0.00 | 0.00 | 0.00 |

## Forward-Boundary 逐 Step 误差
这里使用 `propagated_step_error_stats.csv/step_error_by_step_propagated.csv`，只统计会传入下一步的 forward-boundary 张量；内部诊断 probe（例如 Block2 的 `Q_row_0`）不会进入本表。
| variant | step | domain | worst RMSE layer/name | RMSE | max_abs | rel RMSE/plain RMS | min corr | min corr layer/name |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |

## HE 模数链与 Scale 配置
| variant | block | purpose | modulus chain | scale / conversion boundary |
| --- | --- | --- | --- | --- |
| legacy_deg4 | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, [60,60,60,60,60]` | legacy Block1 graph: GeLU/FFN2/residual/LN-part1 all use he4; CKKS->MPC boundary bit_out=30, s_out=13 |
| legacy_deg4 | Block2 | LN part2 + Q/K/V + QK | `[60,35,60,60,60,60,60,60]` | LN x/sigma/gamma/beta -> s=10 MPC->HE; Wq/Wk/Wv scale=44; legacy high-scale QK path |
| legacy_deg4 | Block3 | softmax: MPC max/sum/reciprocal + HE exp polynomial | `N=32768, [60,38,38,38,38,38,38,38,60] when BLB_LEGACY_SOFTMAX_SCALE38=1; final CKKS->MPC still exits at one remaining 60-bit prime` | QK HE->MPC uses bit_out=20/s=11; legacy Block3 exp polynomial uses scale/primes 38 to avoid the intermittent 40-bit precision cliff while preserving the single-prime CKKS->MPC boundary; softmax output returns ell=30/s=13 |
| legacy_deg4 | Block4 | softmax*V + Wo + attention residual + LN1 part1 | `[60,60,60,60,60,60,60]` | legacy Block4 scale plan; LN1 output boundary ell=30/s=13 |
| legacy_deg4 | Block5 | LN1 part2 + FFN1 + GeLU polynomial | `[60,60,60,60,56,38,40,60]` | degree4 polynomial; GeLU branches CKKS->MPC bit_out=30 with stage timing |
| heopt_deg4 | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, safe coeff_modulus [60,60,60,60,60]` | heopt_deg4 uses the Block1 safe/w38 bridge by default: GeLU=40, FFN2 weight=38, FFN2 output scale stays near 2^76 before the next-LN centering step, then returns to the normal boundary. This avoids the degree4 FFN2 bridge wrap seen with the shorter chain40/w20 path; CKKS->MPC boundary ell/s=30/13. |
| heopt_deg4 | Block2 | LN part2 + Q/K/V + QK | `N=16384, slots=8192, [60,49,52,51,60]` | half-slot MHP path: x/std 62, gamma rescale to 31, Q/K path 53/68/83->31/28; total logical slots unchanged, ciphertext count increases |
| heopt_deg4 | Block3 | softmax: MPC max/sum/reciprocal + HE exp polynomial | `N=32768 by default; N=16384 when BLB_OPT_HE_HALF3/BLB_OPT_HE_HALF34 is enabled; [60,31,31,31,31,31,55,60]` | exp power chain rescale to 31; softmax output boundary unchanged for Block4 |
| heopt_deg4 | Block4 | softmax*V + fused/direct Wo BSGS + attention residual + LN1 part1 | `N=16384, slots=8192, [60,54,56,57,60] (drop/seal order follows user V=24 graph)` | softmax=35, V=24, mask2=49/39, softmax*V 88->31, Wo=22, AttnOut=67, residual=67, LN mean/var final=28 |
| heopt_deg4 | Block5 | LN1 part2 + FFN1 + GeLU polynomial | `[60,51,31,42,31,60]` | degree4 polynomial with optimized rescale placement; GeLU branches CKKS->MPC bit_out=30 |
| heopt_layerwise | Block1 | FFN2 + residual + next LN part1 | `N=16384, slots=8192, safe coeff_modulus [60,60,60,60,60]` | layerwise also uses the Block1 safe/w38 bridge in the v2.0 correctness/performance runs. A rerun with the fast chain40/w20 bridge showed a layer1 Block1/Block2 wrap, so the heavier bridge is kept for correctness rather than reporting an invalid fast-path result. |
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
| heopt_layerwise | HE->MPC |  | ffn_residual | 12 | 30 | 64 | 32 | 25 | 13 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_9 | 1 | 30 |  | 13 |  | 38 |
| heopt_layerwise | MPC->HE | Block1 | gelu_output | 12 | 30 | -1 | 13 |  | 38 |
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
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_19 | 1 | 30 |  | 13 |  | 38 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_20 | 1 | 30 |  | 13 |  | 60 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_21 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_22 | 1 | 30 |  | 10 |  | 31 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_23 | 1 | 30 |  | 11 |  | 28 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_24 | 1 | 30 |  | 13 |  | 35 |
| heopt_layerwise | MPC->HE |  | generic_mpc_to_ckks_25 | 1 | 30 |  | 13 |  | 24 |

## 输出文件
- `variant_summary.csv`
- `block_split_by_variant.csv`
- `conversion_diagnosis.csv`
- `optimization_ratios.csv`
- `conversion_width_events.csv`
- `conversion_width_summary.csv`
- `he_thread_events.csv`
- `he_thread_summary.csv`
- `timer_phase_events.csv`
- `driver_step_events.csv`
- `propagated_step_summary_by_variant.csv`
- `error_key_signals.csv`
- `error_by_layer_summary.csv`
- `complex_ops_by_step.csv`
- `complex_ops_by_component.csv`
- `complex_ops_kernel_vs_blb.csv`