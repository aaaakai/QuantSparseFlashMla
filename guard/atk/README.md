# CSA 双标杆 L2 看护

ATK 的 NPU 节点调用当前仓库的 `qsmla.run`，CPU 节点从相同 seed 重建输入，分别执行同精度 BF16/FP32 标杆和高精度 FP64 标杆。NPU 入口与两条 CPU 标杆的执行记录、原生 XLSX 中每个输出的比对结果都参与最终判定。[执行适配](execute_qsmla_csa.py) · [共同的 CPU 标杆](../../reference/csa_golden.py) · [用例矩阵](recipes.py)

在已构建算子并 `source env.sh` 的环境中，安装 ATK（验证版本 26.9.8）及其 `cv_fused_double_benchmark` 精度比较器。若比较器安装在另一个兼容环境，可将 `ATK_PRIVATE_PKG` 指向已安装的 `atk_private_precision` 包目录。脚本会检查实际加载的 provider。

```bash
DEVICE=0 bash guard/atk/run_guard.sh smoke
DEVICE=0 bash guard/atk/run_guard.sh all
DEVICE=0 START=0 END=2 bash guard/atk/run_guard.sh all  # 含 START，不含 END
DEVICE=0 bash guard/atk/run_guard.sh control            # Y 故意加 1，预期失败
```

ORI 与 CMP 的 8 个 E8M0 scale 按 token、按组分别生成。`tests/kv_layout.py` 另外使用固定字节及两种 NoPE 宽度的 AscendC 真机对比来校验格式。

完整矩阵包含 110 例。第 106–109 号是变长回归（从 0 编号），覆盖 batch 内不同 KV 长度、非整页尾部、长 Query 配短 KV 的空前缀，以及 `S1=4093`、`S2≈100000`。可用 `DEVICE=0 START=106 END=110 bash guard/atk/run_guard.sh all` 单独复测这 4 例。[本版原生双标杆逐例结果](../../results/2026-12-05-variable-lengths/atk-dual-l2.json)

`smoke` 使用固定 seed 8801 采样并补齐 CSA 边界。每次运行在 `RUN_PARENT`（默认 `/dev/shm`）下创建独立目录，控制台打印其路径。`results.json` 给出逐例结论，`native/` 保存 ATK 报告。返回 Y 和请求的 LSE 分别比对。长 Prefill 在 NPU 上执行完整形状，CPU 比较哪些行由每条用例的 `rows` 声明。

| 原生 L2 参数 | 门限 |
|---|---:|
| `max_re_ratio` | 2.0 |
| `avg_re_ratio` | 1.2 |
| `root_mean_squared_ratio` | 1.2 |
| `number_count_radio` | 2.0 |

[原生比较器配置](test_qsmla_csa.yaml) · [原生报告核对脚本](check_report.py)
