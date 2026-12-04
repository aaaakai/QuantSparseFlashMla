# 2026-12-04 模型性能

设备为 Ascend 950DT，CANN 9.3.0，测量版本 `QSMLA_CSA_Decode_20261203`。本目录保存旧版 656 字节 KV 的历史数据。在 `0b37ac4` 的仓库根目录运行 `sha256sum -c results/2026-12-04/implementation.sha256` 可核对本次测量的算子源码。[逐点数据](measurements.csv) · [采样与画图程序](../../benchmarks/README.md)

884 个采样点包含 875 个不同形状。Prefill 模型网格与 B=1 细网格有 9 个独立测量的重复形状。每个点均在同一卡上完成四种调用，总计 3,536 组，每组保留 7 次端到端计时。首行、中间行、末行和因果边界去重后抽查，最大相对 L2 为 0.002491（门限 0.025）。按占用日志和耗时波动整组复测了 141 个点，最终采用的计时窗口中未观测到同卡其他进程重叠。

`S2=1,048,576`、`B=20` 的代表点如下。每格为端到端中位耗时和 MFU。

| 阶段 | QSMLA eager | QSMLA ACL Graph | AscendC eager | AscendC ACL Graph |
|---|---|---|---|---|
| Prefill，S1=8192 | 199.82 ms / 57.52% | 199.68 ms / 57.56% | 754.67 ms / 14.33% | 754.11 ms / 14.34% |
| Decode，S1=6 | 168.84 µs / 49.86% | 188.59 µs / 44.64% | 693.83 µs / 11.42% | 647.28 µs / 12.24% |

## Prefill

![Prefill 端到端 MFU](figures/prefill_mfu.png)

[Prefill 端到端耗时](figures/prefill_latency.png)

## Decode

![Decode 端到端 MFU](figures/decode_mfu.png)

[Decode 端到端耗时](figures/decode_latency.png)
