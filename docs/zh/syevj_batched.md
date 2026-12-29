# SsyevjBatched

## 功能与支持范围

在 Ascend 950 上批量求解同阶 FP32 实对称矩阵的特征值问题 $A_k Q_k = Q_k \operatorname{diag}(W_k)$。参数顺序、连续存储方式和逐矩阵状态参考 [cuSOLVER syevjBatched](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevjbatched)。[设备实现](../../src/syevj_batched/README.md)与 [Ssyevj](syevj.md) 共享 Jacobi 算法。

## 函数原型

在 [cann_ops_solver.h](../../include/cann_ops_solver.h) 中声明。

```c
aclsolverStatus_t aclsolverDnSsyevjBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const float* A, int lda, const float* W, int* lwork,
    aclsolverSyevjInfo_t params, int batchSize);

aclsolverStatus_t aclsolverDnSsyevjBatched(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, float* A, int lda, float* W, float* work, int lwork, int* info,
    aclsolverSyevjInfo_t params, int batchSize);
```

## 参数与存储

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `handle` | Host | 用 `aclsolverCreate` 创建。计算前用 `aclsolverSetStream` 绑定非空流。查询工作区无需绑定流。 |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` 仅求特征值，`ACLSOLVER_EIG_MODE_VECTOR` 同时求特征向量。 |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_LOWER` 只读下三角，`ACLSOLVER_FILL_MODE_UPPER` 只读上三角，均包含对角线。 |
| `n`、`lda`、`batchSize` | Host | 阶数和矩阵个数均非负。列跨度 `lda >= max(1,n)`。 |
| `A` | Device | 长度为 `lda * n * batchSize` 的连续 float 数组。第 k 个矩阵的第 i 行第 j 列位于 `A[k*lda*n + j*lda + i]`，下标从 0 开始。输入三角区应为有限值。VECTOR 收敛时第 j 列为对应的单位特征向量。NOVECTOR 不保证保留输入。每列填充区不变。 |
| `W` | Device | 长度为 `n * batchSize` 的连续 float 数组。`W[k*n + j]` 为第 k 个矩阵的第 j 个特征值。 |
| `lwork` | Host | 整批工作区的 float 元素数。查询时 `A`、`W` 可为 NULL，查询失败保留 `*lwork`。 |
| `work` | Device | 按同一组参数查询后分配 `(size_t)lwork * sizeof(float)` 字节。 |
| `info` | Device | 长度为 `batchSize` 的 int 数组，逐矩阵报告收敛状态。 |
| `params` | Host | 用 `aclsolverDnCreateSyevjInfo` 创建的 [Jacobi 参数对象](../api_list.md#jacobi-特征值求解参数)，同一对象须串行使用。用完后调用 `aclsolverDnDestroySyevjInfo`。 |

`A`、`W`、`work`、`info` 必须是当前设备上互不重叠的缓冲区。计算偏移量和分配大小时请先将乘数提升到 `size_t`。整批输入字节数和工作区元素数须分别能用 `uint64_t` 和 `int` 表示。

当 `n` 和 `batchSize` 均大于 0 时，整批矩阵只下发一次计算内核。向量核路径每个矩阵使用 4 个 float。混合核路径通常为每个矩阵分配独立工作区，整批所需的 float 元素数超过 `INT_MAX` 时，在设备端同步后复用一轮的工作区。

内核选择取决于阶数、批量、是否计算特征向量和设备可用核数。增大批量后，所需工作区可能变小。升级库后请在目标设备上按实际参数重新查询，复用缓冲区时取各次查询结果的最大值。

`batchSize == 0` 时工作区大小为 0，四个 Device 指针均可为 NULL。`n == 0` 且批次非空时工作区大小也为 0，只需提供 Device 数组 `info`，所有项置零。

## 排序、收敛与返回值

默认按矩阵分别升序排列特征值，并同步重排特征向量列。调用 `aclsolverDnXsyevjSetSortEig(params, 0)` 保留 Jacobi 扫描后的列顺序，传入非零值恢复升序。将多个小矩阵打包成一个分块对角矩阵时，关闭排序可保留各块特征值的分组。

每个矩阵按[单矩阵收敛判据](syevj.md#收敛和状态)独立判断，默认相对容差为 FP32 机器精度，最多扫描 100 次。成功提交批量计算后，即使批量大小为 1，`aclsolverDnXsyevjGetResidual` 和 `aclsolverDnXsyevjGetSweeps` 均返回 `ACLSOLVER_STATUS_NOT_SUPPORTED`，保留输出原值。查询工作区或参数校验失败不会覆盖上一次的结果。

- `ACLSOLVER_STATUS_SUCCESS` 表示任务已提交。读取结果或释放缓冲区前须同步绑定的流。`info[k] == 0` 表示收敛，`n+1` 表示该矩阵未收敛或未得到有限结果，其他矩阵仍独立求解。
- 无效参数返回 `ACLSOLVER_STATUS_INVALID_VALUE`。计算时若 `info[0]` 可安全写入，则用 `-i` 表示第 i 个参数有误，从 `jobz` 算起。例如 `lwork` 不足写 -8，`batchSize` 为负写 -11。
- 空句柄返回 `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`，未绑定流的计算请求返回 `ACLSOLVER_STATUS_INVALID_VALUE`。设备架构不匹配返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`，任务下发失败返回 `ACLSOLVER_STATUS_EXECUTION_FAILED`。

## 调用示例

使用默认参数和已绑定流的句柄。在 Device 上为 `a`、`w`、`info` 分配 8 个 float、4 个 float 和 2 个 int。将两个矩阵的下三角连续存为 `{2, 1, 0, 2, 5, 0, 0, -2}` 并复制到 `a`。

```cpp
#include "cann_ops_solver.h"

bool SolvePair(aclsolverHandle_t handle, aclsolverSyevjInfo_t params, float* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
    aclrtStream stream = nullptr;
    if (aclsolverGetStream(handle, &stream) != ACLSOLVER_STATUS_SUCCESS || !stream) return false;
    int lwork = 0;
    if (aclsolverDnSsyevjBatched_bufferSize(handle, mode, lower, 2, a, 2, w, &lwork, params, 2)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    auto status = aclsolverDnSsyevjBatched(handle, mode, lower, 2, a, 2, w, static_cast<float*>(work),
                                          lwork, info, params, 2);
    auto sync = aclrtSynchronizeStream(stream);
    aclrtFree(work);
    int result[2] = {-1, -1};
    return status == ACLSOLVER_STATUS_SUCCESS && sync == ACL_SUCCESS &&
           aclrtMemcpy(result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           result[0] == 0 && result[1] == 0;
}
```

成功后 `w` 中依次为 `{1, 3, -2, 5}`，`a` 的前后各四个元素分别保存两个矩阵的正交特征向量。完整设备初始化和精度校验见[测试程序](../../tests/syevj_batched/syevj_batched_test.cpp)。
