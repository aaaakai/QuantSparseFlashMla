# QSMLA 与 CANN AscendC 的 E8M0 对齐验证

## KV 接口

两池均按物理页打包，每 64 个 FP8 E4M3FN NoPE 通道使用一个 E8M0 scale，每页先存所有 token 的 NoPE 与 BF16 RoPE，再存所有 token 的 scale。CANN 的 448 个 NoPE 通道使用 7 个 scale 加一个填充字节，KV 张量末维 584。模型的 512 个 NoPE 通道使用 8 个 scale，末维 648。张量前几维均为 `[P,128,1]`。模型的 QK/V 为 576/512，CANN 为 512/512。模型 V 取 512 个 NoPE，CANN V 取 448 个 NoPE 和 64 个 RoPE。[构造与解包](../../reference/csa_golden.py) · [直接按偏移写输入的独立测试](../../tests/kv_layout.py)

历史版本 `0b37ac4` 的两个 CPU 标杆共用 656 字节的逐 token 解包，每组 128 个 NoPE 使用一个 FP32 scale。同精度支路模拟 BF16 舍入和 FP32 计算，高精度支路使用 FP64。旧 CANN 对比在 448 个共同通道上重新量化，按各自的解码值计算参考结果。旧三方对比把每组 128 个值的 scale 重复到两个相邻的 64 通道组。[历史性能网格](../2026-12-04/README.md)

## 精度

- Ascend 950DT、yb 环境、CANN 9.3.0.P257 的 ATK 原生双标杆 L2 为 **106/106 PASS**，对实际返回的 Y 和 LSE 分别判定。CPU 字节回归覆盖全部 256 个 E8M0 编码，包括 0x00 和 0xff。两池使用不同数据，相邻的 64 通道组使用不同 scale。[ATK 逐例结果](atk-dual-l2.json) · [字节测试](kv-layout.log)
- 在 `B=1,S2=4096` 上，把 Q 的额外 64 个 NoPE 通道清零，复制公共 KV 原始字节做直接对比。输出先填 NaN，再检查所有行均写出。Decode `S1=6` 和 Prefill `S1=1024` 在公共 448 个 V 通道上，全行最大相对 L2 分别为 **0.0021931** 和 **0.0024495**。QSMLA 的 eager 与 ACL Graph 在完整 Y、LSE 上逐位相同。两种 CPU 标杆另外检查完整的 512 个 V 通道。[P257 对比](ascendc-p257.log) · [指定安装包对比和加载路径](ascendc-home.log)
- P257 使用官方设备 metadata。指定安装目录 `/home/y00987228/Ascend9.3.0` 的设备 metadata 调用在本机报 AICPU 执行异常，用 `ops-transformer_0814` 对应源码的主机 metadata 后，该安装目录的 AscendC 注意力核通过上述两种形状的直接对比。P257 若混用旧源码 metadata，在 Decode 样例的 2,048 个 INT32 字中有 506 个与官方结果不同，只写出首行。两组 Prefill 的 metadata 逐字一致。[metadata 对照](cann-metadata.log)
- 另有 12 个边界用例、12 个 Decode 回放状态，以及 B=2 的 5 个模型形状各两次图回放，涵盖 1M 上下文的 Decode 和 S1=8192 的 Prefill。[边界与回放](boundary-and-replay.json) · [模型抽样](model-graph.log)

在已构建算子和基准程序的环境中，默认命令为 `python tests/kv_layout.py --card 0`。指定安装包与上述对应源码组合使用 `python tests/kv_layout.py --card 0 --host-meta`。运行 `DEVICE=0 bash guard/atk/run_guard.sh all` 可复现 ATK 看护。

## B=1、S1=8192、S2=16384 的三方性能

CANN 9.3.0.P257，Ascend 950DT 7 号卡，同卡依次运行三种实现，固定形状的 metadata 在计时前准备。采样前的设备快照记录到另一个进程，占用 672 MB。采样后的快照显示设备空闲，计时窗口的独占状态未做持续采样。每种实现预热 2 次，分别取 7 次 eager 同步调用的中位数。所有实现使用相同的逻辑 Q/KV、页表、稀疏索引和 softmax scale。为覆盖不同的 V 定义，此用例令模型最后 64 个 NoPE 的反量化值等于 RoPE，同时将对应的额外 Q 通道清零。四个抽样行的 QSMLA 对 AscendC 最大相对 L2 为 0.002938。

| 实现 | 端到端 µs | 端到端 MFU | 端到端模型 MBU | 端到端 MAC 占比 | 主核 mac_ratio |
|---|---:|---:|---:|---:|---:|
| QSMLA，mode 2 | 12610.01 | 45.57% | 2.43% | 49.88% | 50.70% |
| CANN AscendC，mode 2 | 17677.55 | 30.60% | 1.63% | 33.27% | 33.50% |
| GitCode DSL 示例，mode 1 | 28194.62 | 19.18% | 1.02% | 20.96% | 21.50% |

MFU 使用每种实现实际 QK/V 宽度计算有效 FLOPs，峰值取 432 TFLOP/s。MBU 用最低必要模型访存字节除以未开启 profiler 的耗时和 4.0 TB/s。端到端 MAC 占比使用 msprof 同次调用内各核实测 AIC MAC 时间之和除以该次采样的端到端时间。主核一列直接使用 msprof 的 `aic_mac_ratio`。GitCode 示例采用 `quant_mode=1`，ORI 使用 FP8，CMP 使用 FP4。[性能和公共输入哈希](8k16k-three-way.json) · [逐次 PMU 记录](8k16k-pmu-trials.csv) · [已核对的本版内核源码摘要](implementation.sha256)
