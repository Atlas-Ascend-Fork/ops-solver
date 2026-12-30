# 步长批量近似奇异值分解

## 功能说明

要求 m ≥ n ≥ rank ≥ 1，batchSize ≥ 0。A 只读。lda ≥ m，strideA ≥ lda×n，strideS ≥ rank。步长以各数组元素计。每批返回降序的前 rank 个实奇异值。ACLSOLVER_EIG_MODE_VECTOR 输出 U 和 V 的前 rank 列，ldu ≥ m、ldv ≥ n，strideU 和 strideV 分别至少为 ldu×rank 和 ldv×rank。ACLSOLVER_EIG_MODE_NOVECTOR 可传空 U 和 V。

按工作区查询返回的元素数分配内存。单个矩阵的工作集超过 128 KiB 时，每个参与计算的 block 使用独立的全局工作区，并在分配给该 block 的矩阵之间复用。沿用旧版单槽容量时，GM 路径使用一个 block；增加容量可容纳更多并行 block，最多 32 个。零批次需要 0 个元素。单边 Jacobi 最多扫描 100 次，归一化列相关阈值为 1e-6。devInfo 每批一项，收敛为 0，未收敛为 n+1。先分解再截断，缩小 rank 不减少扫描列数。

可选的 Host double 数组 h_RnrmF 长度为 batchSize。传入时同步并回读设备单精度残差。rank=n 时为 ‖A−UΣVᴴ‖F，否则为 |‖UΣVᴴ‖F−‖Σ‖F|。

## 函数原型

```cpp
aclsolverStatus_t aclsolverDnSgesvdaStridedBatched_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz,
                                                              int rank, int m, int n, const float* A, int lda,
                                                              long long strideA, const float* S, long long strideS,
                                                              const float* U, int ldu, long long strideU,
                                                              const float* V, int ldv, long long strideV,
                                                              int* lwork, int batchSize);

aclsolverStatus_t aclsolverDnSgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                   int m, int n, const float* A, int lda, long long strideA,
                                                   float* S, long long strideS, float* U, int ldu,
                                                   long long strideU, float* V, int ldv, long long strideV,
                                                   float* work, int lwork, int* devInfo, double* h_RnrmF,
                                                   int batchSize);

aclsolverStatus_t aclsolverDnCgesvdaStridedBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank, int m, int n, const aclsolverFloatComplex* A,
    int lda, long long strideA, const float* S, long long strideS, const aclsolverFloatComplex* U, int ldu,
    long long strideU, const aclsolverFloatComplex* V, int ldv, long long strideV, int* lwork, int batchSize);

aclsolverStatus_t aclsolverDnCgesvdaStridedBatched(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int rank,
                                                   int m, int n, const aclsolverFloatComplex* A, int lda,
                                                   long long strideA, float* S, long long strideS,
                                                   aclsolverFloatComplex* U, int ldu, long long strideU,
                                                   aclsolverFloatComplex* V, int ldv, long long strideV,
                                                   aclsolverFloatComplex* work, int lwork, int* devInfo,
                                                   double* h_RnrmF, int batchSize);
```

## 参数与输出形状

支持 Ascend 950。矩阵为列主序。T 表示实数接口的 float 或复数接口的 aclsolverFloatComplex。需要读写的设备区间必须在当前设备上，容量足够、按元素对齐且互不重叠。

| 参数 | 方向 | 位置与类型 | 使用说明 |
| --- | --- | --- | --- |
| handle | 输入 | Host aclsolverHandle_t | 已创建并绑定流的句柄。 |
| m, n | 输入 | Host int | 矩阵行数和列数。 |
| lda | 输入 | Host int | 相邻列首地址间隔，至少 max(1,m) 个元素。 |
| jobz | 输入 | Host aclsolverEigMode_t | 仅奇异值或同时生成左右向量。 |
| rank, batchSize | 输入 | Host int | 保留的奇异值个数和批次数。 |
| A | 输入 | Device T | 每批 m×n，输入保持不变。 |
| S | 输出 | Device float | 每批 rank 个值。 |
| U, V | 输出 | Device T | 每批分别为 m×rank 和 n×rank。 |
| ldu, ldv | 输入 | Host int | 向量模式下分别至少为 m 和 n。 |
| strideA, strideS, strideU, strideV | 输入 | Host long long | 相邻批次首地址间隔，按对应数组元素计。 |
| h_RnrmF | 输出 | Host double | 可为空，否则分配 batchSize 个元素。 |
| work | 输入输出 | Device T | 长度为 lwork，查询结果为 0 时可为空。 |
| lwork | 输入输出 | Host int | 查询时传输出地址，执行时传元素数。 |
| devInfo | 输出 | Device int | 每批一个状态，零批次不写入。 |

## 工作区查询与调用顺序

先调用对应的 `_bufferSize` 接口，查询阶段不访问设备数组。按返回的元素数分配工作区后调用计算接口。读取设备结果、复用或释放缓冲区前同步句柄流，并检查 devInfo。

## 返回值

- `ACLSOLVER_STATUS_SUCCESS` 查询成功或计算已提交。
- `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` 句柄为空。
- `ACLSOLVER_STATUS_ARCH_MISMATCH` 当前架构不支持。
- `ACLSOLVER_STATUS_INVALID_VALUE` 参数、工作区或缓冲区不合法。
- `ACLSOLVER_STATUS_EXECUTION_FAILED` 内核启动、同步或数据复制失败。
- `ACLSOLVER_STATUS_ALLOC_FAILED` 临时内存分配失败。
- `ACLSOLVER_STATUS_INTERNAL_ERROR` 发生内部异常。

## C++ 调用示例

调用方提供已绑定流的句柄和设备数组。输入为连续存放的两个 4×2 矩阵，s 和 info 各含两个元素。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t leadingValues(aclsolverHandle_t h, const float* a, float* s, int* info)
{
    auto mode = ACLSOLVER_EIG_MODE_NOVECTOR;
    int size = 0;
    auto status = aclsolverDnSgesvdaStridedBatched_bufferSize(
        h, mode, 1, 4, 2, a, 4, 8, s, 1, nullptr, 1, 0, nullptr, 1, 0, &size, 2);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    aclrtStream stream = nullptr;
    status = aclsolverGetStream(h, &stream);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    void* work = nullptr;
    if (aclrtMalloc(&work, size * sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    status = aclsolverDnSgesvdaStridedBatched(
        h, mode, 1, 4, 2, a, 4, 8, s, 1, nullptr, 1, 0, nullptr, 1, 0,
        static_cast<float*>(work), size, info, nullptr, 2);
    auto sync = aclrtSynchronizeStream(stream);
    auto release = aclrtFree(work);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (sync != ACL_SUCCESS || release != ACL_SUCCESS) return ACLSOLVER_STATUS_EXECUTION_FAILED;
    return ACLSOLVER_STATUS_SUCCESS;
}
```
