# Ssyevj

## 功能与支持范围

`aclsolverDnSsyevj` 用并行 Jacobi 旋转求解 FP32 实对称矩阵的标准特征值问题 $A Q = Q \operatorname{diag}(W)$。[设备实现](../../src/syevj/README.md)对 32 阶及以下的非空矩阵使用 SIMT，对更大的矩阵使用 SIMT 和 Cube 协同执行分块 Jacobi 扫描。接口参数顺序和收敛判据参考 [cuSOLVER syevj](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevj)。

仅 Ascend 950（A5）构建的库导出 `aclsolverDnSsyevj_bufferSize` 和 `aclsolverDnSsyevj`。各架构均支持 [SyevjInfo 参数接口](../api_list.md#jacobi-特征值求解参数)。

## 函数原型

在 [cann_ops_solver.h](../../include/cann_ops_solver.h) 中声明。

```c
aclsolverStatus_t aclsolverDnSsyevj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const float* A, int lda, const float* W, int* lwork, aclsolverSyevjInfo_t params);

aclsolverStatus_t aclsolverDnSsyevj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, float* A, int lda, float* W, float* work, int lwork, int* info, aclsolverSyevjInfo_t params);
```

## 调用约定

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `handle` | Host | 用 `aclsolverCreate` 创建。计算前用 `aclsolverSetStream` 绑定非空流。工作区查询无需绑定流。 |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` 仅求特征值，`ACLSOLVER_EIG_MODE_VECTOR` 同时求特征向量。 |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_LOWER` 只读下三角，`ACLSOLVER_FILL_MODE_UPPER` 只读上三角，均包含对角线。 |
| `n`、`lda` | Host | 阶数 `n >= 0`，列跨度 `lda >= max(1,n)`。工作区元素数须能用 `int` 表示。 |
| `A` | Device | 列主序的 `lda * n` 个 float。选定三角区应为有限值。VECTOR 收敛时第 j 列为 `W[j]` 对应的归一化特征向量，NOVECTOR 下不保证保留原矩阵。每列填充区保持不变。 |
| `W` | Device | 长度为 `n` 的 float 数组，始终按升序输出，忽略 `sortEig`。 |
| `lwork` | Host | 查询输出和计算输入，单位为 float 元素。查询允许 `A`、`W` 为 NULL，失败时保留 `*lwork`。 |
| `work` | Device | 至少分配 `(size_t)lwork * sizeof(float)` 字节。使用相同的 `jobz`、`uplo`、`n` 和 `lda` 查询。 |
| `info` | Device | 单个 int，调用完成后复制到 Host 检查。 |
| `params` | Host | 用 `aclsolverDnCreateSyevjInfo` 创建的[参数对象](../api_list.md#jacobi-特征值求解参数)，初始指针为 NULL。同一对象须串行使用，最后用 `aclsolverDnDestroySyevjInfo` 释放。 |

`A`、`W`、`work`、`info` 必须是当前设备上互不重叠的缓冲区。空矩阵的工作区大小为 0，此时前三个指针可以为 NULL，仍需提供 `info` 和 `params`。空矩阵返回零残差和零次扫描。

当前实现对 $1 \le n \le 32$ 的矩阵仅需 4 个 `float` 记录结果。对 $n > 32$ 的矩阵，令 $m = 32\lceil n/32\rceil$，NOVECTOR 和 VECTOR 分别需要 $m^2 + 33m$ 和 $2m^2 + 33m$ 个 `float`，其中 $33m$ 用于对角线补偿和分块旋转。补齐由求解器内部完成，调用时仍传入原始的 `n` 和 `lda`。升级库后请重新调用 `aclsolverDnSsyevj_bufferSize` 查询工作区大小。

## 收敛和状态

在首次旋转前及每次完整扫描后检查 $\|E\|_F \leq \mathrm{tol}\,\|A\|_F$。$A$ 为原始输入矩阵，$E$ 为当前矩阵的非对角部分。相对容差须为有限非负数，0 选用 FP32 机器精度 $2^{-23}$。默认最多扫描 100 次。计算会同步句柄绑定的流，返回后可用 `aclsolverDnXsyevjGetResidual` 和 `aclsolverDnXsyevjGetSweeps` 查询原量纲下的绝对残差和实际完成的扫描次数。

分块求解时，一次扫描包含 $m/16-1$ 轮配对，每两个对角块恰好配对一次。例如 33 阶矩阵内部补齐至 64 阶，完成 3 轮配对后扫描次数加 1。初始矩阵已满足收敛条件时，扫描次数为 0。

所有扫描在同一个设备任务中执行。矩阵阶数较大或需要多次扫描时，总执行时间可能超过运行环境的单任务超时限制。

- 返回 `ACLSOLVER_STATUS_SUCCESS` 时检查 `info`。0 表示收敛，`n+1` 表示未收敛或未得到可表示的有限结果。达到扫描上限时仍可查询残差和扫描次数。
- 无效参数返回 `ACLSOLVER_STATUS_INVALID_VALUE`。若 `info` 可写，计算接口用 `-i` 表示第 i 个参数有误，编号从 `jobz` 算起。例如 `lda` 不足写 -5，`lwork` 不足写 -8，`params` 非法写 -10。
- 设备架构不受支持，或可用核数无法满足分块求解所需的 1 个 Cube 核和 2 个向量核时，返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
- 空句柄返回 `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`。计算流未绑定时返回 `ACLSOLVER_STATUS_INVALID_VALUE`。设备任务下发、同步或传输失败时返回 `ACLSOLVER_STATUS_EXECUTION_FAILED`。失败的调用不覆盖之前的查询结果。

## 调用示例

求 $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ 的特征值和特征向量。先绑定流并创建 `params`，在 Device 上为 `a`、`w`、`info` 分别分配 4 个 `float`、2 个 `float` 和 1 个 `int`。将 `{2, 1, 0, 2}` 复制到 `a`。选择下三角时，求解器忽略第三个元素。

```cpp
#include "cann_ops_solver.h"

bool Solve2(aclsolverHandle_t handle, aclsolverSyevjInfo_t params, float* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto uplo = ACLSOLVER_FILL_MODE_LOWER;
    int lwork = 0;
    if (aclsolverDnSsyevj_bufferSize(handle, mode, uplo, 2, nullptr, 2, nullptr, &lwork, params)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    auto status = aclsolverDnSsyevj(handle, mode, uplo, 2, a, 2, w, static_cast<float*>(work),
                                   lwork, info, params);
    aclrtFree(work);
    int result = -1;
    return status == ACLSOLVER_STATUS_SUCCESS &&
           aclrtMemcpy(&result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           result == 0;
}
```

返回 `true` 时，`w` 为 `{1, 3}`，`a` 的两列是对应的单位特征向量。特征向量整体取反仍是有效解。设备和句柄初始化可参考[测试程序](../../tests/syevj/syevj_lapack_test.cpp)。

## 精度与测试

[CSV 参数化测试](../../src/syevj/README.md#测试用例)在未选中的三角区填入 NaN，检查是否误读。测试将原矩阵提升到双精度，调用 [LAPACK `DSYEV`](../../tests/common/framework/src/lapack_reference.cpp) 计算参考特征值。令 $D_V$、$D_N$、$D_R$ 分别为 VECTOR、NOVECTOR、参考特征值构成的对角矩阵，$u=2^{-23}$。

[精度检查](../../tests/common/framework/include/solver_test/eigen_checks.h)参考 LAPACK [SDRVST](https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/EIG/sdrvst.f)，用双精度计算以下比值。分母使用安全最小值保护，四项均须小于 [sep.in](https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/sep.in) 中的阈值 60。

1. 重构误差 $\|A-QD_VQ^T\|_1/(\|A\|_1 n u)$。
2. 正交性误差 $\|I-QQ^T\|_1/(n u)$。
3. 模式间差异 $\|D_V-D_N\|_1/(\|D_V\|_1 u)$。
4. 与参考特征值的差异 $\|D_V-D_R\|_1/(\|D_V\|_1 u)$。

[运行测试](../../src/syevj/README.md#运行测试)中列出了完整测试和单独运行 2049 阶回归用例的命令。
