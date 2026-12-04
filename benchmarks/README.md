# 性能测试

E8M0 版的固定模型网格包含 884 个采样点。按累计耗时，eager 和 ACL Graph 的速度为旧接口的 102.66% 和 102.94%。本版另测了 10 个非幂次模型形状，原生 ATK 双标杆 110/110 通过。[固定网格对照与性能图](../results/2026-12-05-model-recovery/README.md) · [一般长度与 AscendC 的同卡对照](../results/2026-12-05-variable-lengths/README.md)

从仓库根目录执行。单测和全量网格都调用同一个模型入口，覆盖 QSMLA eager、QSMLA ACL Graph、CANN AscendC eager 和 CANN AscendC ACL Graph。固定形状和长度下，在计时前用 `aclnnMixedQuantSparseFlashMlaMetadata` 生成并复用 metadata。P257 搭配旧源码的主机 metadata 在 `B=1,S1=6,S2=4096` 只写出了首行。搭配 `/home/y00987228/Ascend9.3.0` 与 `ops-transformer_0814` 时，可以用 `--host-meta` 选择对应源码的 metadata。对新安装可用 `tests/kv_layout.py --card 0` 或其 `--host-meta` 选项做全行对比。

## 构建 AscendC 对照

先按根目录 README 构建 `qsmla_host.so`。对照程序还需要 CANN 9.3.0 的两个 `aclnn_mixed_quant_sparse_flash_mla*` 头文件和同版本 `ops-transformer` 源码中的 metadata 实现。`OPS_ATTENTION` 指向含 `mixed_quant_sparse_flash_mla_metadata/op_kernel_aicpu/` 的 `attention` 目录。

```bash
export OPS_ATTENTION=/path/to/ops-transformer/attention
bash benchmarks/cann_comparison/build.sh
mkdir -p runs
python benchmarks/bench_batch.py 0 runs/decode.jsonl --case 1 6 1024
python benchmarks/bench_batch.py 0 runs/prefill.jsonl --case 1 8192 16384
python benchmarks/bench_batch.py 0 runs/variable.jsonl --case 3 4093 100003
```

`build.sh` 从源码编译 `bridge.so` 和 `host_metadata.so`。单点 JSONL 保存四种模式各自 7 次计时、中位数、MFU、有效 token 对数和 CPU 抽样误差。相同输出文件会跳过已经成功的形状与模式。

## 完整网格

| 组 | B | S1 | S2（token） | 采样点 |
|---|---|---|---|---:|
| Prefill 模型 | 1–20 | 1024、4096、8192 | 1024、10240、102400、1048576 | 240 |
| Prefill 细采样 | 1 | 1024、4096、8192 | 1024–131072，每 1024 取一点 | 384 |
| Decode | 1–20 | 6 | 1024 至 1048576 逐档翻倍，另加 10240、102400 | 260 |

```bash
bash benchmarks/run_sweep.sh runs/full 0                 # 一个空闲 NPU 跑完全部形状
# 或将 6 个分片分配给多张空闲设备
QSMLA_MONITOR=1 bash benchmarks/run_sweep.sh runs/full-multi 0 1 2 3 4 5
```

输出目录使用新名字。`raw/` 保存逐次记录，`logs/` 保存分片和卡号，完成后会生成 `measurements.csv`、`summary.json` 和四张图。`QSMLA_MONITOR=1` 启用 `npu-smi` 采样，计时前等待卡上其他进程退出，可用 `python benchmarks/audit.py runs/full-multi runs/full-multi/selection.json` 筛出需要复测的点。

MFU 的有效计算量为 `有效 ORI 与 CMP 对数之和 × 2 × 64 × (Dqk + 512)`。分母为 `432 TFLOP/s × 端到端秒数`。两侧使用相同的页表排列、索引和有效长度。两种维度各自验证 CPU 参考行，对比程序复制共同的 448 个 NoPE 通道、64 个 BF16 RoPE 及前 7 个 E8M0 scale，AscendC 第 8 个元数据字节填零。

## 重画已有结果与采集流水

仓库的 2026-12-04 全量网格来自 `0b37ac4` 的旧 KV 格式。重画现有结果只需要 Python、Matplotlib 及中文字体（如 Noto Sans CJK SC）。脚本会先核对形状覆盖、同卡对照、每点 7 次计时的中位数及 MFU。

```bash
python benchmarks/report.py results/2026-12-04/measurements.csv \
    --figures runs/redraw --date 2026-12-04
```

`msprof` 可采集同一形状的七次完整 QSMLA eager 调用。分析稳态时使用靠后的调用，按索引解析和注意力主核查看时间线及管线利用率。

```bash
mkdir -p runs
msprof --application="python benchmarks/profile_model.py --device 0 --case 20 6 1048576" \
    --output="$PWD/runs/msprof" --aic-metrics=PipeUtilization
```
