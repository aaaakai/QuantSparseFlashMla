# QSMLA 修正 KV 接口后的模型网格

2026-12-05 在 Ascend 950DT 上比较 648 字节 E8M0 页格式和提交 `0b37ac41df14a4f9bf4bff395164f8a1a3a2ddc4` 的 656 字节格式。Q 为 `[T,64,576]`，KV 为 `[P,128,1,648]`，每 64 个 NoPE 通道使用独立的 E8M0 scale。eager 和 ACL Graph 通过同一个 C++ 调度入口调用同一组 Catlass DSL 核。

## 端到端结果

以同卡旧版耗时除以本版耗时，100% 表示持平。几何平均给每个采样点相同权重，累计速度用各点中位耗时之和计算。图模式计同步回放。数据构造、编译和捕获在计时窗口外。每次测量预热 2 次，保留 7 次同步样本，均在 Python 启动前设置 `PYTORCH_NPU_ALLOC_CONF=page_size:1g`。

| 网格 | 点数 | eager 几何平均 | ACL Graph 几何平均 | eager 累计速度 | ACL Graph 累计速度 |
|---|---:|---:|---:|---:|---:|
| Prefill 主网格 | 240 | 100.21% | 100.55% | 102.64% | 103.12% |
| Prefill，B=1 细网格 | 384 | 98.50% | 98.66% | 99.16% | 99.23% |
| Decode | 260 | 90.42% | 91.88% | 90.32% | 91.80% |
| 全部采样点 | 884 | 96.50% | 97.12% | 102.08% | 102.50% |

采样覆盖 875 个不同形状。主网格与细网格重叠的 9 个形状各自单独测量。每一对均核对网格、形状、模式、设备编号和有效 token 对数。Prefill 主网格、细网格和 Decode 分别使用 1、4、3 号卡。Decode 的最终对照按连续的 5 个 batch 分组，交替新旧运行顺序。

同卡对照中，eager 有 570/884 点、ACL Graph 有 582/884 点耗时不超过旧版的 105%。若直接与原始 12 月 4 日记录相比，两种模式的逐点几何平均速度分别为 97.64% 和 100.76%。

设备进程采样与计时窗口相交且存在其他进程，或 7 次耗时的中位数及高分位同时有明显波动，比较程序会做质量标记。本次 0/1768 对带标记。去除标记后，eager 有 884 点、速度 96.50%，ACL Graph 有 884 点、速度 97.12%。设备轮询覆盖有限，完整组和质量筛选组均在汇总文件中保留。另有 29 个细网格形状和 10 个主网格形状做了双版本整组复测。选择依据为占用或耗时波动标记，以及同卡旧版与历史旧版的耗时比超出 [1/1.2, 1.2]。每个选中形状的双方、两种模式均采用复测值，首轮与复测原始数据另存于 raw/。

![同卡速度分布](grid_recovery.png)

## 代表形状

耗时单位为 µs，MFU 为本版完整调用。Prefill 的长序列细网格以 `B=1` 独立重测。

| 网格与形状 (B,S1,S2) | 旧 eager | 新 eager | 新 MFU | 旧图模式 | 新图模式 | 新 MFU |
|---|---:|---:|---:|---:|---:|---:|
| prefill (1, 1024, 1024) | 504.03 | 425.36 | 49.09% | 528.02 | 462.40 | 45.16% |
| prefill (8, 1024, 1048576) | 7562.51 | 8567.57 | 67.07% | 7647.50 | 8588.73 | 66.91% |
| fine_prefill (1, 8192, 102400) | 6888.66 | 6952.23 | 82.66% | 6908.08 | 6965.80 | 82.50% |
| prefill (20, 8192, 1048576) | 190072.86 | 182386.11 | 63.01% | 188747.45 | 181952.85 | 63.16% |
| decode (8, 6, 1048576) | 93.31 | 105.97 | 31.77% | 114.01 | 122.58 | 27.47% |
| decode (20, 6, 1048576) | 152.81 | 177.99 | 47.29% | 165.80 | 193.13 | 43.59% |

退化最大的单点分别如下。

| 范围 | 模式 | (B,S1,S2) | 旧版 µs | 本版 µs | 耗时变化 |
|---|---|---|---:|---:|---:|
| Prefill 主网格 | eager | (3, 1024, 1048576) | 2623.14 | 3262.92 | +24.4% |
| Prefill 主网格 | graph | (3, 1024, 1048576) | 2641.86 | 3282.80 | +24.3% |
| Prefill，B=1 细网格 | eager | (1, 1024, 131072) | 895.84 | 957.40 | +6.9% |
| Prefill，B=1 细网格 | graph | (1, 1024, 95232) | 910.41 | 968.71 | +6.4% |
| Decode | eager | (6, 6, 102400) | 87.18 | 117.57 | +34.9% |
| Decode | graph | (6, 6, 65536) | 102.96 | 123.92 | +20.4% |

## 实现和流水

- 长 Prefill 在一次调用内按序列整理 CMP 页，只整理 ORI 滑窗可能访问的页。临时存储在同一流上跨序列复用，实际页号和 scale 在每次回放时重新读取。
- 短 Query 配长 KV 直接读取选中的 payload。索引解析核确定物理 token 后提前读取 8 个 E8M0 编码，并按注意力核成对搬运 payload 的顺序写出。中大 batch 的 Decode 采用相同路径。
- 注意力核把每组 16 个 token 的 scale 连续搬入片上缓冲区，一个向量指令组展开 8 个 token 的因子。首块 ORI 滑窗和高分数在线 softmax 回退沿用各自的页读取逻辑。
- 小 S2 根据因果可见长度减少 CMP tile。带长空前缀的大 batch 按有效后缀合批。

以下为 6 号卡 `(8,6,1048576)` 的 `msprof PipeUtilization`。各核分别取最后 5 次任务的中位数。计时与上表的端到端采样独立。

| 版本 | 解析核 µs | 注意力核 µs | 主核 AIV MTE2 µs | 主核 AIV Scalar µs | 主核 AIC MAC 比例 |
|---|---:|---:|---:|---:|---:|
| 旧版 | 7.04 | 63.36 | 36.30 | 30.28 | 75.9% |
| 本轮早期 E8M0 | 6.74 | 94.40 | 56.80 | 40.32 | 54.0% |
| 解析阶段提前取 scale | 13.32 | 69.28 | 36.04 | 35.26 | 69.2% |
| 本版 | 13.35 | 67.90 | 35.38 | 35.40 | 70.6% |

## 正确性与复现

沿用 ATK 原生 `cv_fused_double_benchmark` 与原来的四项门限，106/106 PASS。专项覆盖独立 E8、重复 token、非法页、页表和有效长度变动、纯 scale 原地修改，以及大分数回退。专项对所有输出进行图回放与 eager 的逐位对比，并对记录中列出的行用两条 CPU 标杆检查。每个性能点另外抽查输出行。

[ATK 逐例和门限](validation/atk-dual-l2.json) · [Decode 与长 Prefill 回放](validation/slabValidate.log) · [九个请求跨块回放](validation/multiraw.log) · [描述符逐项比较](validation/rescheck.log)

在仓库根目录用下列命令重算表格和曲线。`raw/` 中的六个测量文件保留所有 7 次计时，`profile/` 保留 msprof 原始摘要。

```bash
d=results/2026-12-05-e8-grid
python benchmarks/compare_model_grid.py --new "$d"/raw/new-{P,F,D}.jsonl.gz \
  --old "$d"/raw/old-{P,F,D}.jsonl.gz --historic results/2026-12-04/measurements.csv \
  --occupancy "$d/raw/occupancy.jsonl.gz" --out "$d"
python benchmarks/plot_grid_recovery.py "$d"
mkdir -p "$d/reproduced-source"
tar -xzf "$d/reproduce/kernel-sources.tar.gz" -C "$d/reproduced-source"
(cd "$d/reproduced-source" && sha256sum -c ../implementation.sha256)
```

`reproduce/` 保存此次测量的形状列表和驱动。在独立的旧版和本版检出目录中分别构建 host 和 CANN comparison bridge，source 各自的 `env.sh`，再用对应版本的 Python 执行。模型网格、细网格和 Decode 对应 `prefillall`、`fine_prefillall`、`decodeall`。两个驱动使用相同的 shape、种子和 token 对数，各自生成对应格式的真实 KV 页。

```bash
export PYTORCH_NPU_ALLOC_CONF=page_size:1g
python "$d/reproduce/drive.py" "$d/reproduce/decodeall" 3 current-decode.jsonl
# 在旧版已 source 的环境中，用指向本报告的绝对路径调用 oldrive.py。
```

[各点配对结果](pairs.jsonl.gz) · [完整和质量筛选结果](summary.json)
