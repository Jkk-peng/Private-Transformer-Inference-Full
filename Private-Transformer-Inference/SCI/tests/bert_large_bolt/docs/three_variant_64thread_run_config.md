# BLB 三变体 64 线程运行配置

本文档固定当前用于 BERT-large BLB 三变体的正确性诊断配置和最快性能配置，供后续在新服务器上复现实验时使用。

## 环境约定

- 服务器: `10.60.45.114`
- SSH: `ssh -p 8822 root@10.60.45.114`
- 工作位置: 必须在 Docker 内的 `/workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt`
- Git 分支基线: `he-64thread-v20260609`
- 二进制: `../../build/bin/ckks_bert_large_main`
- 权重: `/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt`
- 数据集: `/var/tmp/root-home/model_weights/bolt/quantize/mrpc`

不要在宿主机上直接运行或写入实验数据。大规模 debug dump 结束后必须清理远端中间目录。

## 统一基础配置

三变体都使用下面的公共配置。后续脚本应优先复用这一组变量，避免性能报告和正确性报告使用不同路径。

当前分支也提供了可直接复用的脚本:

```bash
source scripts/env_64thread_base.sh
```

```bash
export CPU_THREADS=64
export HE_THREADS=64
export MPC_THREADS=64
export THREADS_PER_PARTY=64
export BLB_LOCAL_THREADS=64
export BLB_MPC_THREADS=64
export BLB_CONVERSION_THREADS=64
export BLB_HE_CORE_THREADS=64
export BLB_HE_CORE_MAX_THREADS=64

export OMP_NUM_THREADS=64
export ALICE_OMP_NUM_THREADS=64
export BOB_OMP_NUM_THREADS=64
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=false
export MALLOC_ARENA_MAX=8

export BLB_BLOCK4_PREP_THREADS=64
export BLB_BLOCK4_PRODUCT_THREADS=64
export BLB_BLOCK4_DIAG_TO_COL_THREADS=64
export BLB_BLOCK4_DIAG_TO_COL_TLS_PARALLEL=1
export BLB_BLOCK5_GELU_HE_THREADS=64
export BLB_BLOCK5_GELU1_POLY=16384

export BLB_BLOCK2_QK_PREP_THREADS=64
export BLB_BLOCK2_QK_PRODUCT_THREADS=64
export BLB_BLOCK2_MHP_PACK_THREADS=64
export BLB_BLOCK2_QKV_PACK_THREADS=64

export BLB_COL_BSGS_PRODUCT_SEGMENTS=16
export BLB_BLOCK4_WO_PRODUCT_SEGMENTS=16
export BLB_BLOCK4_FUSED_WO_PRODUCT_SEGMENTS=16
export BLB_BLOCK1_FFN2_PRODUCT_SEGMENTS=16
export BLB_BLOCK5_FFN1_PRODUCT_SEGMENTS=16

export BLB_COL_BSGS_BABY=16
export BLB_BLOCK4_WO_BSGS_BABY=16
export BLB_BLOCK4_FUSED_WO_BSGS_BABY=16
export BLB_BLOCK1_FFN2_BSGS_BABY=16
export BLB_BLOCK5_FFN1_BSGS_BABY=16

export BLB_BLOCK2_CKKS2MPC_MERGE_OUTPUTS=1
export BLB_BLOCK5_CKKS2MPC_MERGE_GELU_BRANCHES=1
export BLB_BLOCK5_CKKS2MPC_MERGE_ALL_GELU_INPUTS=1

export BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK=1
export BLB_BLOCK4_V_VALID_LANE_MASK=1
export BLB_BLOCK4_VALID_LANE_MASK_NORESCALE=1
export BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE=auto
export BLB_BLOCK4_DUMMY_PAD_LANES=1
export BLB_BLOCK4_SAFE_VALID_LANE_MASK=0

export BLB_LEGACY_SOFTMAX_SCALE38=1
export BLB_LEGACY_SOFTMAX_SAFE_CHAIN=0

export BLB_HEAD_ELL=30
export BLB_HEAD_SCALE=13
export BLB_HEAD_TANH_POLY=1
export BLB_HEAD_TANH_POLY_CLIP=10
export BLB_HEAD_TANH_POLY_DEGREE=31
export BLB_HEAD_TANH_POLY_SCALE=20
export BLB_HEAD_TANH_LEGACY=1

export BLB_ENCODER_FINAL_REVEAL=1
```

## 三变体定义

由 `scripts/run_e2e_three_variants_full.sh` 管理。

- `legacy_deg4`: legacy HE 图，degree-4 GeLU，多数路径保留 legacy 行为。
- `heopt_deg4`: HE 图优化，Block4 V=24，fused/direct Wo BSGS，degree-4 GeLU。
- `heopt_layerwise`: HE 图优化，layerwise degree GeLU。

推荐显式指定:

```bash
export RUN_VARIANTS="legacy_deg4 heopt_deg4 heopt_layerwise"
```

不要用 `RUN_VARIANTS=""` 表示只跑 plain reference。脚本里空字符串会回退为默认三变体。只生成 plain reference 时使用:

```bash
export RUN_VARIANTS="__plain_only__"
```

## 正确性诊断配置

用途: 定位 layer/step 误差、生成中间 compare 表、分析 scale 和 corr。

该模式会写大量 step dump，不能用于性能计时。`BLB_CKKS_DEBUG_DUMP=1` 会改变部分 C++ 内部执行形态，例如某些 debug 分支会从并行改成串行，因此 debug correctness 只能作为诊断路径，不等价于最快性能路径。

推荐只对一个 input id 和一个变体开:

```bash
cd /workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt

RUN_ROOT="reports/debug_id${ID}_${VARIANT}_$(date +%Y%m%d_%H%M%S)"

RUN_PLAIN=1 \
RUN_VARIANTS="${VARIANT}" \
RUN_COMPARE=1 \
BLB_CKKS_DEBUG_DUMP=1 \
BLB_CKKS_DEBUG_DUMP_TAG=OUT \
BASE_PORT=23840 \
scripts/run_e2e_three_variants_full.sh "${ID}" "${RUN_ROOT}"

python3 scripts/make_e2e_three_variant_perf_report_v2.py "${RUN_ROOT}" \
  > "${RUN_ROOT}/report_v2.stdout.log" \
  2> "${RUN_ROOT}/report_v2.stderr.log"
```

诊断后保留小摘要即可，删除大目录:

```bash
tar -czf /tmp/debug_summary.tgz \
  "${RUN_ROOT}"/heopt_layerwise/compare/*.csv \
  "${RUN_ROOT}"/heopt_layerwise/compare/*.json \
  "${RUN_ROOT}"/heopt_layerwise/compare/report.md \
  "${RUN_ROOT}"/heopt_layerwise/secure_dump/final_logits_alice.txt \
  "${RUN_ROOT}"/heopt_layerwise/run/*.time \
  "${RUN_ROOT}"/plain_*.log \
  "${RUN_ROOT}"/status.log

rm -rf "${RUN_ROOT}" "${RUN_ROOT}.driver.stdout" "${RUN_ROOT}.driver.stderr"
```

## 最快性能配置

用途: 端到端性能和最终 logits 正确性。该模式不得打开中间 compare 或 CKKS debug dump。

```bash
cd /workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt

RUN_ROOT="perf_reports/e2e_perf_ids_${IDS_TAG}_full_64t_$(date +%Y%m%d_%H%M%S)"

export RUN_COMPARE=0
export BLB_CKKS_DEBUG_DUMP=0
export BLB_HE_INTERNAL_DEBUG_DUMP=0
export BLB_CKKS2MPC_DEBUG_REVEAL=0
export BLB_SOFTMAX_HEEXP_STAGE_DECODE=0
export BLB_SOFTMAX_HEEXP_DIRECT_DECODE_TRACE=0

scripts/run_e2e_three_variants_full.sh "${ID}" "${RUN_ROOT}/id${ID}_three_variants"
python3 scripts/make_e2e_three_variant_perf_report_v2.py \
  "${RUN_ROOT}/id${ID}_three_variants" \
  > "${RUN_ROOT}/id${ID}_three_variants/report_v2.stdout.log" \
  2> "${RUN_ROOT}/id${ID}_three_variants/report_v2.stderr.log"
```

多 input id 重复实验时必须使用不同 input id，并按变体分组跑，便于复用 offline/plain reference 和比较稳定性:

1. 先为每个 id 生成 plain reference。
2. 连续跑所有 id 的 `legacy_deg4`。
3. 连续跑所有 id 的 `heopt_deg4`。
4. 连续跑所有 id 的 `heopt_layerwise`。
5. 最后只比较最终 performance-mode logits 与同一个 exact plaintext model reference。

## 当前基准结果

最近一次三 input id、三变体 full performance 批次:

- input ids: `403`, `404`, `405`
- 模式: `RUN_COMPARE=0`, `BLB_CKKS_DEBUG_DUMP=0`
- 本地报告: `SCI/tests/bert_large_bolt/perf_reports/e2e_perf_grouped_ids_403_404_405_full_64t_20260612_031806/aggregate_report/report.md`

最终 pred/label 全部匹配。HE core 平均:

| 变体 | HE core online 平均 |
| --- | ---: |
| `legacy_deg4` | 337.17s |
| `heopt_deg4` | 169.78s |
| `heopt_layerwise` | 168.64s |

已知现象:

- `heopt_layerwise` 在 id403/id404 可到约 154s，id405 抖到约 197s。
- 旧 v2.0 id407 记录中 `heopt_layerwise` HE core 为约 139.15s。
- id405 的 CPU 有效占用明显下降，involuntary context switches 显著升高，说明新服务器调度/抢占/NUMA 或内存带宽抖动会影响 HE core。
- id404 曾出现一次 performance batch 异常 logits，后续单独 debug 和 no-debug recheck 均未复现。不要用单次性能异常直接判定算法错误，应在相同 input id 上重跑 no-debug final logits。

## 结果判定

最终 logits 应统一对比 `plain_real` exact model reference。报告中还会保留 matching graph reference，用于分离安全图近似误差和 HE/MPC 实现误差。

推荐记录:

- exact plaintext logits 和 label
- performance secure logits 和 pred
- RMSE/max abs vs exact plaintext
- RMSE/max abs vs matching graph plaintext
- HE core online/offline
- MPC online/offline
- conversion online/offline
- 5 个 HE block 的细分时间
- 关键 HE/MPC/scaling 配置

## 清理规则

远端每次大跑后检查:

```bash
df -h /workspace
du -sh reports perf_reports 2>/dev/null || true
ps -eo pid,ppid,pcpu,pmem,comm,args | grep -E "ckks_bert_large|run_e2e_three" | grep -v grep || true
```

常规状态下:

- `reports` 应为空或接近空。
- `perf_reports` 只保留最终需要拉取的报告目录。
- 大型 debug dump 拉取小摘要后必须删除。
