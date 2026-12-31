# 三变体 64 线程性能模式完整报告

- 远端目录：`/workspace/Private-Transformer-Inference/SCI/tests/bert_large_bolt/perf_reports/e2e_perf_grouped_ids_403_404_405_full_64t_20260612_031806`
- 输入 ID：`403`, `404`, `405`（三次为不同输入）。
- 执行顺序：先生成三份 plaintext reference，然后 `legacy_deg4 x3`、`heopt_deg4 x3`、`heopt_layerwise x3`。
- 性能模式：`RUN_COMPARE=0`，`BLB_CKKS_DEBUG_DUMP=0`，不跑中间 step compare，只用最终 logits 与 plaintext reference 对比。
- 线程配置：`CPU_THREADS=64`, `HE_THREADS=64`, `MPC_THREADS=64`, `BLB_HE_CORE_THREADS=64`, `BLB_CONVERSION_THREADS=64`，BSGS/product 分段为 16。
- 清理状态：plain trace 已删除，仅保留 per-id report、summary、最终 secure logits、日志和聚合 CSV。

## 聚合结果

| 变体 | n | HE core 均值(s) | HE core min/max(s) | online 均值(s) | conversion 均值(s) | MPC online 均值(s) | RMSE vs exact 均值 | RMSE vs matching graph 均值 | label 全匹配 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Legacy deg4 | 3 | 337.172 | 311.807/365.606 | 1286.846 | 638.090 | 311.584 | 0.052411 | 0.395760 | True |
| HE opt deg4 | 3 | 169.780 | 163.864/173.646 | 1083.846 | 648.597 | 265.469 | 0.044122 | 0.403852 | True |
| HE opt + layerwise | 3 | 168.643 | 153.831/197.215 | 1067.046 | 632.671 | 265.732 | 0.761869 | 0.633096 | True |

## 每次运行最终 logits 与误差

| input | 变体 | secure logits | exact plain logits | secure pred/label | HE core(s) | online(s) | offline reusable(s) | RMSE exact | max exact | RMSE matching | max matching |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 403 | Legacy deg4 | `[5.37854, -4.80029]` | `[5.286958127129708, -4.681829632207728]` | 0/0 | 365.606 | 1377.712 | 408.922 | 0.105878 | 0.118460 | 0.376616 | 0.495592 |
| 403 | HE opt deg4 | `[5.29602, -4.69226]` | `[5.286958127129708, -4.681829632207728]` | 0/0 | 171.829 | 1072.120 | 427.763 | 0.009770 | 0.010430 | 0.469807 | 0.603622 |
| 403 | HE opt + layerwise | `[4.94946, -4.33093]` | `[5.286958127129708, -4.681829632207728]` | 0/0 | 154.884 | 1032.022 | 400.530 | 0.344264 | 0.350900 | 0.795850 | 0.958503 |
| 404 | Legacy deg4 | `[-4.55261, 4.12244]` | `[-4.5831163014048215, 4.153265152780759]` | 1/1 | 334.102 | 1262.269 | 345.328 | 0.030666 | 0.030825 | 0.761199 | 0.808183 |
| 404 | HE opt deg4 | `[-4.48181, 4.05432]` | `[-4.5831163014048215, 4.153265152780759]` | 1/1 | 173.646 | 1098.921 | 432.634 | 0.100133 | 0.101306 | 0.691990 | 0.740063 |
| 404 | HE opt + layerwise | `[-2.79675, 2.12378]` | `[-4.5831163014048215, 4.153265152780759]` | 1/1 | 153.831 | 1061.770 | 429.050 | 1.911794 | 2.029485 | 0.994150 | 1.109814 |
| 405 | Legacy deg4 | `[-5.79468, 5.57727]` | `[-5.775943434129086, 5.554795757717162]` | 1/1 | 311.807 | 1220.556 | 332.272 | 0.020690 | 0.022474 | 0.049464 | 0.067983 |
| 405 | HE opt deg4 | `[-5.79565, 5.57971]` | `[-5.775943434129086, 5.554795757717162]` | 1/1 | 163.864 | 1080.496 | 418.614 | 0.022462 | 0.024914 | 0.049758 | 0.068953 |
| 405 | HE opt + layerwise | `[-5.75024, 5.52185]` | `[-5.775943434129086, 5.554795757717162]` | 1/1 | 197.215 | 1107.346 | 533.507 | 0.029547 | 0.032946 | 0.109287 | 0.144168 |

## 关键观察

- 三变体在 403/404/405 上最终 label 均匹配 plaintext exact label，没有出现本轮早先 id400 那种 layerwise 翻转。
- `heopt_layerwise` 平均 HE core 为 168.643s；id403/id404 接近 154s，id405 为 197.215s，未达到 139s 目标。该值为 HE core online 估计，不包含 conversion/MPC online。
- `heopt_deg4` 平均 HE core 为 169.780s，`legacy_deg4` 平均 337.172s。当前新机 CPU 观察仍未吃满 64 核。
- layerwise 对 exact plaintext 的误差在 id404 较大（RMSE 1.91，max 2.03），但最终 label 正确；详见 id404 的 `report_v2/report.md`。
- 本批次未运行中间 compare，符合性能模式要求；最终 logits 对比由 report generator 从 `secure_dump/final_logits_alice.txt` 与 plaintext summaries 计算。

## 文件索引

- 聚合 CSV：`aggregate_report/all_runs_summary.csv`, `aggregate_report/aggregate_by_variant.csv`。
- 每个 input 的详细报告：`id403_three_variants/report_v2/report.md`, `id404_three_variants/report_v2/report.md`, `id405_three_variants/report_v2/report.md`。
- 进度与运行日志：`progress.tsv`, `batch_status.log`。
