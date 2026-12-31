# aclsolverDnCheevj

仅 Ascend 950（A5）构建的库导出 `aclsolverDnCheevj` 和 `aclsolverDnCheevj_bufferSize`。接口参考 [cuSOLVER Cheevj](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevj)，用 Jacobi 旋转求解单精度复数 Hermitian 矩阵的标准特征值问题 $AQ=Q\operatorname{diag}(W)$。特征值为实数，特征向量满足 $Q^H Q=I$。原有的 [aclsolverCheevj](cheevj.md) 使用独立的 Host 接口。

一次求解多个同阶矩阵可使用 [aclsolverDnCheevjBatched](cheevj_batched.md)。批量接口异步下发，逐矩阵返回收敛状态。

## 函数原型

声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)。

```c
aclsolverStatus_t aclsolverDnCheevj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const aclsolverFloatComplex* A, int lda, const float* W,
    int* lwork, aclsolverSyevjInfo_t params);

aclsolverStatus_t aclsolverDnCheevj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, aclsolverFloatComplex* A, int lda, float* W,
    aclsolverFloatComplex* work, int lwork, int* info, aclsolverSyevjInfo_t params);
```

## 参数与工作区

| 参数 | 位置 | 约定 |
| --- | --- | --- |
| `handle` | Host | 用 `aclsolverCreate` 创建。计算前用 `aclsolverSetStream` 绑定非空流。查询工作区时无需绑定流。 |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` 仅求特征值，`ACLSOLVER_EIG_MODE_VECTOR` 同时求特征向量。 |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_LOWER` 读取下三角，`ACLSOLVER_FILL_MODE_UPPER` 读取上三角。对角线只取实部。 |
| `n`、`lda` | Host | 阶数 `n >= 0`，相邻列的复数元素跨度 `lda >= max(1,n)`。工作区元素数须能用 `int` 表示。 |
| `A` | Device | 列主序，容量为 `lda * n` 个 `aclsolverFloatComplex`，每个元素依次为 FP32 实部和虚部。读取的分量须为有限值。VECTOR 收敛后第 j 列为 `W[j]` 对应的单位特征向量。NOVECTOR 下不保证保留输入。列尾填充区保持不变。 |
| `W` | Device | 长度为 `n` 的 `float` 数组。单矩阵始终按升序返回，忽略 `sortEig`。 |
| `lwork` | Host | 查询输出和计算输入，单位为 **aclsolverFloatComplex 元素**。查询允许 `A`、`W` 为 NULL，失败时保留 `*lwork`。 |
| `work` | Device | 按相同参数查询，至少分配 `(size_t)lwork * sizeof(aclsolverFloatComplex)` 字节。 |
| `info` | Device | 单个 `int`。计算结束后拷回 Host 检查。 |
| `params` | Host | 用 [aclsolverDnCreateSyevjInfo](../api_list.md#jacobi-特征值求解参数) 创建，初始指针为 NULL。对同一对象的调用须串行，最后用 `aclsolverDnDestroySyevjInfo` 释放。 |

`A`、`W`、`work`、`info` 必须位于当前设备且互不重叠。`n = 0` 时 `lwork = 0`，前三个指针可为 NULL，仍须提供 `info` 和 `params`。空矩阵的 `info`、残差和扫描次数均为 0。

## 收敛与状态

首次旋转前及每次完整扫描后，检查非对角部分 $E$ 是否满足 $\|E\|_F \leq \mathrm{tol}\,\|A\|_F$。相对容差须为有限非负数，默认值 0 选用 $2^{-23}$。默认最多扫描 100 次。计算接口同步句柄绑定的流。返回后用 `aclsolverDnXsyevjGetResidual` 和 `aclsolverDnXsyevjGetSweeps` 查询原量纲下的绝对残差和实际扫描次数。

- `ACLSOLVER_STATUS_SUCCESS` 时，`info = 0` 表示收敛，`info = n + 1` 表示未收敛或结果无法用有限 FP32 表示。
- 无效参数返回 `ACLSOLVER_STATUS_INVALID_VALUE`。计算接口在 `info` 可写时写入 `-i`，编号从 `jobz` 算起，如 `lda` 不足写 -5，`lwork` 不足写 -8，`params` 无效写 -10。
- 空句柄返回 `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`，不支持的架构返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。设备任务下发、同步或结果传输失败返回 `ACLSOLVER_STATUS_EXECUTION_FAILED`。失败的调用保留上次的查询结果。

## 调用示例

假设已绑定流并创建 `params`，在 Device 上分别为 `a`、`w`、`info` 分配 4 个复数、2 个实数和 1 个整数。将列主序数组 `{{2,0}, {3,4}, {0,0}, {2,0}}` 复制到 `a`。以下示例读取下三角，得到特征值 -3 和 7。

```cpp
#include "cann_ops_solver.h"

bool Solve2(aclsolverHandle_t handle, aclsolverSyevjInfo_t params,
            aclsolverFloatComplex* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto uplo = ACLSOLVER_FILL_MODE_LOWER;
    int lwork = 0;
    if (aclsolverDnCheevj_bufferSize(handle, mode, uplo, 2, a, 2, w, &lwork, params)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(aclsolverFloatComplex), ACL_MEM_MALLOC_HUGE_FIRST)
        != ACL_SUCCESS) return false;
    auto status = aclsolverDnCheevj(handle, mode, uplo, 2, a, 2, w,
                                   static_cast<aclsolverFloatComplex*>(work), lwork, info, params);
    aclrtFree(work);
    int result = -1;
    return status == ACLSOLVER_STATUS_SUCCESS &&
           aclrtMemcpy(&result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST)
               == ACL_SUCCESS && result == 0;
}
```

## 实现和测试

[设备内核](../../src/cheevj/arch35/cheevj_kernel.cpp)对 32 阶及以下的非空矩阵在向量核 UB 内完成扫描。更大的矩阵补齐到 32 的倍数，向量核计算局部酉变换，使用 [Cube](../../src/cheevj/arch35/cheevj_cube.h) 更新 $A_{ij}\leftarrow J_i^H A_{ij}J_j$ 和可选的 $Q_i\leftarrow Q_iJ_i$。所有扫描在同一个设备任务中执行，大矩阵或过多扫描可能超出运行环境的单任务时限。

[测试程序](../../tests/cheevj/arch35/cheevj_lapack_test.cpp)逐行读取[精度用例表](../../tests/cheevj/arch35/cheevj_test.csv)，用双精度 LAPACK ZHEEV 验证特征值，并检查矩阵重构误差、酉性和两种输出模式的一致性。[运行方法](../../tests/cheevj/README.md)。
