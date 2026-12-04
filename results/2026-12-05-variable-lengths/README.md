# 模型范围内的一般序列长度

2026-12-05 在 Ascend 950DT 上验证本仓库的 CSA `quant_mode=2` 实现。10 个 `(B,S1,S2)` 的 S1 和 S2 均为非 2 的幂，且 S2 均未对齐 128。选点覆盖模型的短 Query、长 Prefill、100K 到接近 1M 的上下文，以及 20 个请求的 Decode。

## 精度

| 检查 | 结果 |
|---|---|
| ATK 原生 `cv_fused_double_benchmark` | 110/110 通过，含新增的 4 个一般长度用例。Y 和启用的 LSE 分别检查，沿用原门限 |
| eager 与同一入口的 ACL Graph | 每个形状捕获一次，回放 4 个输入状态，40/40 次整份 Y 和 LSE 逐位一致 |
| 尾页无效区 | 将 ORI 和 CMP 尾页的无效 payload、scale 改为与造数不同的值，10/10 个形状的整份 Y、LSE 与改写前逐位一致 |
| CPU 同精度与 FP64 对照 | 初始、缩短、再次增长共 30 组状态，累计比对 1109 个 Query 行次。两条标杆对应的最大行相对 L2 为 0.003435、0.002948，门限为 0.012、0.014 |
| LSE | 对同精度和 FP64 标杆的最大绝对误差分别约为 `2.861e-6` 和 `2.380e-6`，门限均为 `1e-4` |
| 不等长 Query 的通用接口 | 同一 batch 的 S1 为 `[1021,1033]`。`cu_seqlens_q` 与 `seqused_q` 的完整输出相同，13 个选定行通过双标杆 |

每个请求按 `ceil(S2/128)` 分配逻辑页。造数器分别打乱两侧所有物理页的位置，长度张量始终保存真实 token 数。每次图回放保留输入张量地址，按请求分别缩短、增长 ORI 与 CMP 有效长度。短 Query 检查所有行，长 Prefill 抽取请求首尾、空前缀与可见区交界、滑窗边界以及跨 8192 行提交边界的行。页载荷使用 16 页可重现的随机数据循环填充，NPU 分配实际的物理页数，两侧使用独立数据。

[原生 ATK 逐例判定](atk-dual-l2.json) · [40 次回放、实际长度与双标杆抽样行](replay.jsonl) · [不等长 Query 回归](ragged-api.jsonl) · [字节布局与 CANN 公共 448 通道对照](api-layout.log) · [重新构建后的示例](build-and-example.log) · [性能驱动检查](smoke.log)

## 端到端性能

CANN 9.3.0.P257、`torch_npu==2.14.0`、`ascend-catlass-dsl==2.2.1`。在进程启动前设置 `PYTORCH_NPU_ALLOC_CONF=page_size:1g`。每个形状的四种调用在同一张卡上测试，造数、编译和捕获在计时窗口外。计时阶段预热 2 次，取随后 7 次调用加 NPU 同步的中位数，`lse=False`。AscendC 复用按实际形状和长度生成的官方设备 metadata。两侧使用相同的页表、稀疏索引与有效长度，AscendC 的 QK/V 适配为 512/512，QSMLA 为 576/512。

| B | S1 | S2 | QSMLA eager µs | QSMLA 图 µs | eager MFU | 图 MFU | AscendC eager µs | AscendC 图 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 6 | 2047 | 90.83 | 114.73 | 32.38% | 25.64% | 184.26 | 147.33 |
| 4 | 15 | 2049 | 101.31 | 132.17 | 41.43% | 31.76% | 230.05 | 200.95 |
| 2 | 1023 | 4095 | 2186.39 | 2206.40 | 65.64% | 65.05% | 4500.03 | 4476.10 |
| 2 | 2051 | 1025 | 2186.73 | 2182.76 | 19.13% | 19.17% | 1566.48 | 1541.15 |
| 1 | 1025 | 10241 | 916.41 | 932.51 | 78.46% | 77.11% | 2308.23 | 2282.02 |
| 9 | 1025 | 32769 | 8138.75 | 8159.07 | 79.51% | 79.31% | 20060.07 | 20008.20 |
| 3 | 4093 | 100003 | 10386.85 | 10411.79 | 82.93% | 82.73% | 26703.30 | 26655.72 |
| 1 | 8191 | 100003 | 6880.07 | 6899.49 | 83.51% | 83.28% | 17774.44 | 17741.08 |
| 1 | 8191 | 1048573 | 7404.53 | 7443.41 | 77.60% | 77.19% | 29979.04 | 29927.30 |
| 20 | 6 | 1048573 | 170.96 | 193.87 | 49.24% | 43.42% | 571.98 | 543.23 |

MFU 按 `有效 ORI 与 CMP 对数 × 2 × 64 × (Dqk + Dv) / (432 TFLOP/s × 同步端到端秒数)` 计算。`(2,2051,1025)` 每条请求前 1026 行没有可见 KV，QSMLA eager/图耗时均高于 AscendC。其余 9 个形状的两种模式下 QSMLA 耗时均较低。性能脚本的四种调用均通过各自维度的 CPU 行抽检。23 份占用快照中，3、4 号卡只观测到对应测试进程，有 20/40 个短计时窗口与轮询直接重叠。[逐次计时、有效对数与两种实现的 MFU](performance.jsonl) · [设备占用轮询](occupancy.jsonl) · [受测源码 SHA256](implementation.sha256)

## 复现

构建模型入口、AscendC 对照并激活环境后，从仓库根目录运行。[工程 README](../../README.md) · [ATK 精度看护](../../guard/atk/README.md) · [构建 AscendC 对照](../../benchmarks/README.md)

```bash
export PYTORCH_NPU_ALLOC_CONF=page_size:1g
python tests/variable_lengths.py --card 0
python tests/shared_api_regression.py 0
DEVICE=0 bash guard/atk/run_guard.sh all
mkdir -p runs
python tests/variable_lengths.py --list > runs/variable-cases.txt
while read -r b s1 s2; do
    python benchmarks/bench_batch.py 0 runs/variable.jsonl --case "$b" "$s1" "$s2"
done < runs/variable-cases.txt
sha256sum -c results/2026-12-05-variable-lengths/implementation.sha256
```
