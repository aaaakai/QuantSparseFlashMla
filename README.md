# QuantSparseFlashMla

面向 Ascend 950DT 的 Catlass DSL 量化稀疏 MLA 推理算子。模型通过同一个 PyTorch 算子在 eager 和 ACL Graph 中运行 CSA Prefill 与 Decode。Q/K 每头含 512 个 NoPE 通道和 64 个 RoPE 通道，输出保留 512 个 Value 通道。

## 算子介绍

每个 Query 同时读取两组 KV，两组共用一次 softmax。

| 来源 | 选择规则 | 用途 |
|---|---|---|
| ORI KV | `ori_mask_mode=4`，左窗 127、右窗 0 | 连续读取截至当前位置的最多 128 个历史 token |
| CMP KV | `cmp_ratio=1`，`cmp_mask_mode=3` | 按稀疏索引选择因果可见范围内的 token，每行最多 2048 个槽 |

令 `r` 为请求内从 0 开始的 Query 行号，`s` 为该请求的 Query 长度。对各自长度为 $L$ 的 ORI 和 CMP，分别计算右开端点 $e=\max(0,L-s+r+1)$。ORI 读取 $[\max(0,e-128), e)$。CMP 在前 `min(2048, e)` 个槽内按序扫描，遇到首个 `-1` 终止，跳过越界 token 和无效物理页，保留重复合法项。`S1>S2` 时前面的行可以为空。

两侧有效条目组成集合序列 $J$。令 $k_j=[\mathrm{NoPE}_j,\mathrm{RoPE}_j]$，$v_j=\mathrm{NoPE}_j$。RoPE 通道参与 QK 打分。输入提供已经过旋转的分量。

$$
z_j=\alpha q_h^\top k_j,\qquad
\mathrm{LSE}_h=\log\sum_{j\in J}\exp z_j,\qquad
Y_h=\sum_{j\in J}\exp(z_j-\mathrm{LSE}_h)\,v_j .
$$

`softmax_scale` 默认取 $\alpha=1/\sqrt{576}=1/24$。空行的 Y 和 LSE 均为零。[CPU 参考实现](reference/csa_golden.py)

### 特性与约束

| 项目 | 本实现 |
|---|---|
| 设备与运行方式 | Ascend 950DT（NPU ARCH 3510），推理前向，PyTorch eager / 原生 ACL Graph |
| 模型配置 | CSA，`quant_mode=2`，`cmp_ratio=1`，64 个 Q 头共享 1 个 KV 头 |
| Query | BF16，TND，形状 `[T,64,576]` |
| ORI / CMP KV | 两个独立的 PA_BBND 页池，页长 128，形状均为 `[P,128,1,648]` |
| KV 量化 | 每个 token 含 512 个 E4M3FN NoPE，按每 64 通道共享一个 E8M0 scale，共 8 个。64 个 RoPE 分量以 BF16 保存 |
| 模型长度 | `B=1…20`，模型入口每个请求的 S1 相等，`T=B×S1`。固定采样点为 `6/1024/4096/8192`，并实测了区间内的一般整数。每侧实际 KV 长度可按请求取 `0…128W`，页表宽度 `W≤8192`，最大容量 1,048,576 token |

### 调用关系

```text
PyTorch eager / ACL Graph 捕获
          │
          ▼
attention → torch.ops.qsmla_csa_model.attention
          │
          ├─ 按形状准备工作区，必要时整理页数据
          ├─ 设备端解析长度、页表、ORI 滑窗和 CMP 稀疏索引
          └─ Catlass DSL 注意力核：反量化 → QK → 在线 softmax → PV → Y、可选 LSE
```

C++ 适配层负责校验、分配和发核。设备计算由 Catlass DSL 实现。两种模式共用调度代码和设备核，调用方传入页表、长度和索引，工作区内的索引描述由算子生成。[模型入口](implementation/qsmla_csa_model.py) · [主机调度](implementation/qsmla_host.cpp) · [设备计算](implementation/qsmla_csa.py)

## 快速开始

测试环境使用 Linux、CANN 9.3.0、`ascend-catlass-dsl==2.2.1`、PyTorch `2.14.0+cpu` 和 `torch_npu==2.14.0`。在对应 Python 环境中，从仓库根目录运行以下命令。构建需支持 C++20 的 `g++`，也可用 `CXX` 指定编译器。

```bash
source /path/to/cann-9.3.0/set_env.sh
export CANNBOTDSL_NATIVE_BINARY_MODE=off
source env.sh
bash implementation/build_host.sh
python examples/model.py --device 0
```

构建生成 `implementation/qsmla_host.so`，DSL 核在首次调用时编译。示例创建真实的 E8M0 页式 KV，执行 eager 和图回放并逐位检查两份输出。[可运行示例](examples/model.py)

## 接口

```python
from qsmla_model_graph import attention

y, lse = attention(q, ori_kv, cmp_kv, ori_table, cmp_table,
                   sparse_indices, ori_lengths, cmp_lengths,
                   lse=True, softmax_scale=1 / 24)
```

### 输入与输出

| 参数 | 类型和形状 | 说明 |
|---|---|---|
| `q` | BF16 `[T,64,576]` | 每个请求的行连续排列，每头依次为 512 NoPE、64 RoPE |
| `ori_kv`、`cmp_kv` | `uint8` 或 `float8_e4m3fn` `[P,128,1,648]` | 两种 dtype 都承载相同编码的字节，两个物理页池可有不同页数 |
| `ori_table`、`cmp_table` | INT32 `[B,W]` | 分别将本请求的逻辑页号映射到物理页号，两个表宽可不同，`1≤W≤8192` |
| `sparse_indices` | INT32 `[T,2048]` 或 `[T,1,2048]` | 每行的 CMP 逻辑 token 索引 |
| `ori_lengths`、`cmp_lengths` | INT32 `[B]` | 两侧逐请求的实际 token 数，例如 `S2=10241` 分配 81 页，长度仍传 `10241` |
| `y`、`lse` | BF16 `[T,64,512]`、FP32 `[1,T,64]` | `lse=False` 时第二个返回值是 FP32 `[0]` 空张量 |

### 一致性要求

- 张量均须连续并位于同一张 NPU。页表给每个请求保留足够的逻辑页，单侧所需宽度为 `max(1, ceil(max(lengths)/128))`。`B` 个请求独占物理页时需要 `B×W` 页。末页只使用有效长度以内的 token。
- 每页先放 `128×640` 个 payload 字节。每个 token 的 payload 依次为 512 个 NoPE 字节、128 个 RoPE 字节。页尾按 token 顺序存放 `128×8` 个 E8M0 字节。token `t`、组 `g` 的 scale 偏移为 `128*640 + 8*t + g`。有限指数解码为 `2**(code-127)`，`0xff` 表示 NaN。迁移历史 656 字节缓存时，需从源数据按组重新量化、打包。[打包和解包函数](reference/csa_golden.py) · [字节级校验](tests/kv_layout.py)
- 图捕获前，在目标设备上预热相同形状和输出选项。回放前可原地更新 Q/KV、索引、页表和两侧实际长度。输入形状或绑定地址变化时重新捕获。[变长回放测试](tests/variable_lengths.py) · [KV 原地更新测试](tests/model_kv_update.py)
- batch 内各请求的 **Query 长度也不同**、需要显式 `cmp_topk_length` 或 `cmp_mask_mode=0` 时，可调用通用接口 `qsmla.run`。该接口接受 `cu_seqlens_q` 或 `seqused_q` 之一，并读取校验长度。满足模型配置的等长 Query 走同一 `attention`。[关键字接口](implementation/qsmla.py) · [两种长度表示的对照](tests/shared_api_regression.py)

## 精度测试

原生 ATK 使用同精度和 FP64 两条 CPU 标杆，按 `cv_fused_double_benchmark` 的 L2 门限评估。两条标杆读取与 NPU 相同的量化字节。同精度标杆模拟 BF16 反量化舍入和 softmax 权重舍入，并在 FP32 中累加。高精度标杆用 FP64 反量化、打分、求 softmax 和加权求和。[标杆](reference/csa_golden.py) · [ATK 配置与门限](guard/atk/README.md)

```bash
python tests/kv_layout.py                              # CPU，检查页内布局和 E8M0 编码
python tests/variable_lengths.py --card 0              # 10 个一般长度形状，真实图捕获与回放
python tests/shared_api_regression.py 0                # 模型入口及不等长 Query
DEVICE=0 bash guard/atk/run_guard.sh all               # 需安装 ATK 原生双标杆比较器
```

本版原生 ATK **110/110 通过**。另有 10 个模型形状覆盖 128-token 尾页、`S1>S2` 空前缀、batch 内不同有效 KV 长度和图回放时跨页缩短、增长。40 次回放的整份 Y/LSE 与 eager 逐位一致。长 Prefill 在选定行上计算 CPU 双标杆，短 Query 逐行检查。[一般长度的逐项记录与误差](results/2026-12-05-variable-lengths/README.md)

## 性能

下表为 Ascend 950DT 实测的变长模型点。每种调用预热后取 7 次同步端到端耗时的中位数，包含索引解析及注意力计算。图模式统计回放。MFU 使用实际可见 ORI/CMP 对数，峰值取 432 TFLOP/s。

| B | S1 | S2 | eager 耗时 µs | eager MFU | ACL Graph 耗时 µs | ACL Graph MFU |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 4093 | 100003 | 10386.85 | 82.93% | 10411.79 | 82.73% |
| 1 | 8191 | 100003 | 6880.07 | 83.51% | 6899.49 | 83.28% |
| 1 | 8191 | 1048573 | 7404.53 | 77.60% | 7443.41 | 77.19% |
| 20 | 6 | 1048573 | 170.96 | 49.24% | 193.87 | 43.42% |

同形状 CANN AscendC 对照将 NoPE 适配为 448，保留 64 个 RoPE 通道，页末维为 584。10 个点中有 9 个两种模式下均快于 AscendC。在 `(2,2051,1025)` 上 QSMLA eager 为 2186.73 µs，AscendC 为 1566.48 µs。[全部变长点、AscendC 对照和原始计时](results/2026-12-05-variable-lengths/README.md)

固定模型网格另测了 884 个采样点，覆盖 875 个不同形状。相对旧 656 字节接口，E8M0 版的逐点速度几何平均为 eager 97.39%、ACL Graph 97.92%，按整套累计耗时计算的速度为 102.66%、102.94%。[全量性能图与 Decode 剩余差距](results/2026-12-05-model-recovery/README.md) · [性能测试和 msprof 复现](benchmarks/README.md) · [旧接口与 AscendC 的历史对照](results/2026-12-04/README.md)
