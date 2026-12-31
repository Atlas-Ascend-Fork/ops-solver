# aclsolverDnCheevjBatched

在 Ascend 950（A5）上批量求解同阶 FP32 复数 Hermitian 矩阵的特征值和可选的特征向量。每个矩阵独立满足 $A_k Q_k = Q_k \operatorname{diag}(W_k)$，特征值为实数。接口复用[单矩阵 Cheevj](dn_cheevj.md) 的 Jacobi 旋转算法。

## 函数原型

声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)。

```c
aclsolverStatus_t aclsolverDnCheevjBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const aclsolverFloatComplex* A, int lda, const float* W,
    int* lwork, aclsolverSyevjInfo_t params, int batchSize);

aclsolverStatus_t aclsolverDnCheevjBatched(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, aclsolverFloatComplex* A, int lda, float* W,
    aclsolverFloatComplex* work, int lwork, int* info,
    aclsolverSyevjInfo_t params, int batchSize);
```

## 参数与存储

`n >= 0`，`lda >= max(1, n)`，`batchSize >= 0`。所有矩阵共用阶数、列跨度和求解参数。计算偏移量和分配大小时将乘数先提升到 `size_t`。下表中的下标从 0 开始。

| 参数 | 位置 | 约定 |
| --- | --- | --- |
| `handle` | Host | 用 `aclsolverCreate` 创建。计算前通过 `aclsolverSetStream` 绑定非空流。查询工作区无需绑定流。 |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_VECTOR` 在收敛时将特征向量按列写回 A。`ACLSOLVER_EIG_MODE_NOVECTOR` 只求特征值，输入可能被覆盖。 |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_UPPER` 读取上三角，`ACLSOLVER_FILL_MODE_LOWER` 读取下三角。对角线只读取实部。读取的分量应为有限值。 |
| `A` | Device | 连续打包的列主序矩阵，共 `batchSize * lda * n` 个 `aclsolverFloatComplex`。第 k 个矩阵的元素 (i,j) 位于 `A[k*lda*n + j*lda + i]`。列尾填充不变。 |
| `W` | Device | 共 `batchSize * n` 个 `float`。`W[k*n + j]` 对应第 k 个矩阵的第 j 列特征向量。 |
| `lwork` | Host | 整批工作区的 **aclsolverFloatComplex 元素数**。查询时允许 A 和 W 为 NULL，查询失败保留原值。 |
| `work` | Device | 按相同参数查询后分配至少 `(size_t)lwork * sizeof(aclsolverFloatComplex)` 字节。 |
| `info` | Device | 长度为 `batchSize` 的 `int` 数组，逐矩阵报告状态。 |
| `params` | Host | 使用 [Jacobi 参数接口](../api_list.md#jacobi-特征值求解参数) 创建和销毁。同一对象须串行使用。 |

A、W、work、info 均位于当前设备，所用区域互不重叠。整批矩阵的字节数应可用 `uint64_t` 表示。一次非空求解只下发一个[设备内核](../../src/cheevj/arch35/cheevj_kernel.cpp)。

- `batchSize == 0` 时 `lwork = 0`，四个 Device 指针均可为 NULL。
- `n == 0` 且批次非空时 `lwork = 0`，只需提供 info，所有项在绑定流上置零。
- `n == 1` 时无需工作区。特征值取对角线实部，VECTOR 返回单位向量。
- 2～32 阶时，每个向量核在 UB 内独立求解矩阵，每个矩阵需要 2 个复数元素的工作区。
- 更大矩阵由向量核与 Cube 核分组、分轮求解。通常每个矩阵使用独立工作区，整批所需元素数超过 `INT_MAX` 时按一轮的并发矩阵数分配并在设备端复用。请在目标设备按实际批量查询。

## 排序与状态

默认每个矩阵的特征值分别升序排列，特征向量列同步重排。调用 `aclsolverDnXsyevjSetSortEig(params, 0)` 保留 Jacobi 扫描后的列顺序。收敛判据、默认相对容差和扫描上限与[单矩阵接口](dn_cheevj.md)相同。

**计算异步提交。** 返回 `ACLSOLVER_STATUS_SUCCESS` 后，读取结果或释放缓冲区前须同步绑定的流。`info[k] == 0` 表示收敛，`info[k] == n + 1` 表示未收敛或结果无法用有限 FP32 表示，其他矩阵继续求解。成功提交后，即使 `batchSize == 1`，残差和扫描次数查询也会返回 `ACLSOLVER_STATUS_NOT_SUPPORTED` 并保留输出原值。工作区查询或参数校验失败不改变上一次的查询结果。

参数错误返回 `ACLSOLVER_STATUS_INVALID_VALUE`，可安全回写时只将 `info[0]` 置为负参数序号，从 `jobz` 算起。工作区不足为 -8，批量为负为 -11。空句柄、设备架构不匹配和任务提交失败的返回值见[单矩阵接口](dn_cheevj.md)。

## 示例与测试

假设已绑定流并创建默认参数对象。在 Device 上为 A、W 和 info 分别分配 8 个复数、4 个实数和 2 个整数。将两个 2 阶矩阵按列连续存为 `{{2,0},{3,4},{0,0},{2,0}, {5,0},{0,0},{0,0},{-2,0}}`。以下示例读取下三角，得到特征值 `{-3,7,-2,5}`。

```cpp
#include "cann_ops_solver.h"

bool SolvePair(aclsolverHandle_t handle, aclsolverSyevjInfo_t params,
               aclsolverFloatComplex* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
    aclrtStream stream = nullptr;
    if (aclsolverGetStream(handle, &stream) != ACLSOLVER_STATUS_SUCCESS || !stream) return false;
    int size = 0;
    if (aclsolverDnCheevjBatched_bufferSize(handle, mode, lower, 2, a, 2, w, &size, params, 2)
        != ACLSOLVER_STATUS_SUCCESS) return false;
    void* work = nullptr;
    if (aclrtMalloc(&work, size * sizeof(aclsolverFloatComplex), ACL_MEM_MALLOC_HUGE_FIRST)
        != ACL_SUCCESS) return false;
    const auto status = aclsolverDnCheevjBatched(handle, mode, lower, 2, a, 2, w,
        static_cast<aclsolverFloatComplex*>(work), size, info, params, 2);
    const auto sync = aclrtSynchronizeStream(stream);
    aclrtFree(work);
    int result[2] = {-1, -1};
    return status == ACLSOLVER_STATUS_SUCCESS && sync == ACL_SUCCESS &&
           aclrtMemcpy(result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST)
               == ACL_SUCCESS && result[0] == 0 && result[1] == 0;
}
```

[设备测试](../../tests/cheevj_batched/cheevj_batched_test.cpp)对[批量用例表](../../tests/cheevj_batched/cheevj_batched_test.csv)中的每一行运行两种输出模式，逐矩阵检查 LAPACK ZHEEV 参考特征值、矩阵重构误差和酉性。配置 CANN、GoogleTest、LAPACK 和 BLAS 后在仓库根目录运行。

```bash
python3 -m pytest -q tests/cheevj_batched/ut
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=cheevj_batched --run
```
