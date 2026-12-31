# Jacobi 特征值求解器的公共参数

[syevj_info.cpp](syevj_info.cpp) 实现参数对象的创建、销毁、配置和结果查询。各架构共用这 7 个 [C 接口](../../../docs/api_list.md#jacobi-特征值求解参数)。[syevj_info_internal.h](syevj_info_internal.h) 定义 Host 端的参数和结果，供各求解器读取配置、记录结果。

## 计算接口接入约定

A5 支持 FP32 实对称矩阵和 FP32 复数 Hermitian 矩阵的单矩阵及批量特征分解。各自的 Host 入口负责工作区规划和任务下发，向 Kernel 传递所需标量。`aclsolverSyevjInfo_t` 指向 Host 对象，对同一对象的操作须串行执行。

| 计算目录 | 特征值排序 | 求解完成后的结果记录 |
| --- | --- | --- |
| [syevj](../../syevj/README.md) | 升序 | `RecordResult(residual, executedSweeps)` |
| [cheevj（A5）](../../../docs/zh/dn_cheevj.md) | 升序 | `RecordResult(residual, executedSweeps)` |
| [syevjBatched](../../syevj_batched/README.md) | 由 `sortEig` 控制 | `RecordBatched()` |
| [cheevjBatched](../../../docs/zh/cheevj_batched.md) | 由 `sortEig` 控制 | `RecordBatched()` |
| [sygvj](../../sygvj/arch35/README.md) | 升序 | `RecordResult(residual, executedSweeps)` |

## 按需编译与测试

全量构建时，CMake 只编译一次 `syevj_info.cpp`。按需构建时，`SOLVER_OPS` 包含 `syevj`、`syevj_batched`、`sygvj` 或 A5 的 `cheevj`、`cheevj_batched` 时会引入这 7 个接口。

公共参数的 [Host 单元测试](../../../tests/syevj/ut/syevj_info_test.cpp)和 [C 接口冒烟测试](../../../tests/syevj/syevj_test.c)都在 `tests/syevj` 下。以下命令在仓库根目录运行，无需 NPU。

```bash
# Host 单元测试，覆盖参数校验和结果状态切换
python3 -m pytest -q tests/syevj/ut

# 配置 CANN 环境后，编译并单独验证动态库中的 C 接口
bash build.sh --soc=ascend950 --ops=syevj
ctest --test-dir build -R '^syevj_info_c_api$' --output-on-failure
```

在 Ascend 950 上可追加 `--run`，同时执行 [Ssyevj 设备精度测试](../../syevj/README.md#运行测试)。
