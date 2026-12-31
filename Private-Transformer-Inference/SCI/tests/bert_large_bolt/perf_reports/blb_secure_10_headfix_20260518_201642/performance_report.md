# BLB Secure CKKS/MPC Inference Performance Report

- Run directory: `/tmp/blb_secure_10_headfix_20260518_201642`
- Completed samples included: `8` (0, 1, 2, 3, 4, 5, 6, 7)
- Output directory: `/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt/perf_reports/blb_secure_10_headfix_20260518_201642`
- Scope: parsed from Alice logs plus `results.tsv`; incomplete samples are excluded.

## Summary

| metric | value |
|---|---:|
| secure pred == plaintext pred | 8/8 |
| secure pred == label | 7/8 |
| avg loop time (12 encoder layers) | 8128.31 s |
| avg head time | 4.63 s |
| avg total observed time | 8132.94 s |
| avg communication | 40.52 GiB |
| avg rounds | 19424 |

## Per-Sample Quality And Cost

| id | total_s | loop_s | head_s | comm_GiB | rounds | rmse | max_abs | secure/plain | label |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8130.02 | 8125.38 | 4.64 | 40.52 | 19424 | 0.559143 | 0.65369 | 1/1 | 1 |
| 1 | 8145.15 | 8140.54 | 4.61 | 40.52 | 19424 | 0.523263 | 0.60584 | 0/0 | 0 |
| 2 | 8125.27 | 8120.65 | 4.62 | 40.52 | 19424 | 0.540013 | 0.56324 | 0/0 | 0 |
| 3 | 8118.30 | 8113.69 | 4.61 | 40.52 | 19424 | 0.625962 | 0.68396 | 1/1 | 1 |
| 4 | 8131.44 | 8126.81 | 4.63 | 40.52 | 19424 | 0.359252 | 0.43677 | 0/0 | 0 |
| 5 | 8127.67 | 8123.02 | 4.65 | 40.52 | 19424 | 0.544808 | 0.56458 | 1/1 | 1 |
| 6 | 8149.94 | 8145.32 | 4.62 | 40.52 | 19424 | 0.111353 | 0.15747 | 1/1 | 0 |
| 7 | 8135.70 | 8131.07 | 4.63 | 40.52 | 19424 | 0.525339 | 0.59778 | 1/1 | 1 |

## Average Time By Driver Step

| step | component | avg_s | std_s | min_s | max_s | count |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Block1 pre-QKV LN nonlinear (MPC rsqrt) | 0.057 | 0.018 | 0.001 | 0.085 | 96 |
| 2 | Block2 LN part2 + QKV + QK^T | 83.521 | 1.430 | 79.182 | 85.194 | 96 |
| 3 | Block3 softmax | 23.863 | 0.083 | 23.716 | 24.207 | 96 |
| 4 | Block4 softmax*V + Wo + LN1 part1 | 306.480 | 1.051 | 304.407 | 312.613 | 96 |
| 5 | Block4/5 LN1 nonlinear (MPC rsqrt) | 0.061 | 0.004 | 0.056 | 0.074 | 96 |
| 6 | Block5 LN1 part2 + FFN1 + GeLU poly | 147.530 | 0.414 | 146.965 | 149.369 | 96 |
| 7 | Block5 GeLU nonlinear (MPC cmp/mux) | 3.366 | 0.023 | 3.325 | 3.413 | 96 |
| 8 | FFN2 bridge + residual + next LN part1 | 112.480 | 0.268 | 112.047 | 113.547 | 96 |

## Parsed MPC / Conversion Sub-Events

| event | avg_s | std_s | min_s | max_s | count |
|---|---:|---:|---:|---:|---:|
| block4_reported | 265.818 | 1.003 | 263.884 | 271.411 | 96 |
| block2_reported | 39.078 | 0.150 | 38.919 | 39.998 | 96 |
| attention_total | 36.430 | 0.141 | 36.247 | 37.307 | 96 |
| softmax_power_exp | 19.443 | 0.077 | 19.311 | 19.736 | 96 |
| attention_part1 | 11.638 | 0.062 | 11.523 | 11.962 | 96 |
| head_wall | 4.628 | 0.015 | 4.607 | 4.652 | 8 |
| softmax_recip_lut | 3.554 | 0.024 | 3.499 | 3.612 | 96 |
| gelu_nonlinear_threaded | 3.365 | 0.023 | 3.323 | 3.411 | 96 |
| softmax_exp_data | 0.331 | 0.004 | 0.319 | 0.340 | 96 |

## Communication / Rounds Notes

The current binary prints exact end-to-end communication and round counts at final output.  It also prints some `get_comm()` checkpoint deltas at internal MPC boundaries, but not a complete entry/exit pair for every block.  Therefore this report keeps exact total communication in `per_sample_summary.csv` and stores raw checkpoint deltas in `comm_round_checkpoints.csv` instead of pretending they are full per-block costs.

## Generated Files

- `per_sample_summary.csv`
- `per_layer_steps.csv`
- `step_time_aggregate.csv`
- `mpc_subevent_times.csv`
- `mpc_subevent_aggregate.csv`
- `he_kernel_events.csv`
- `he_kernel_aggregate.csv`
- `conversion_counts.csv`
- `comm_round_checkpoints.csv`
- `chart_avg_step_time.svg`
- `chart_avg_subevent_time.svg`
- `chart_total_time_by_sample.svg`
- `chart_comm_rounds_by_sample.svg`
- `chart_quality_by_sample.svg`
