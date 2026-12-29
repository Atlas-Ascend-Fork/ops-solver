# 双对角约化

## 功能说明

设 r = min(m,n)，m、n 非负，lda ≥ max(1,m)。计算 A = Q B Pᴴ。m ≥ n 时 B 为上双对角矩阵，否则为下双对角矩阵。实数 D 和 E 分别保存主对角线和相邻对角线，长度为 r 和 max(0,r−1)。A 原地保存反射向量，tauq 和 taup 各含 r 个系数。用 [orgbr/ungbr](orgbr.md) 分别生成两个因子。

原地计算，工作区大小为 0，可传空 work。devInfo 是设备整数，成功写 0。空矩阵不访问数据。

## 函数原型

```cpp
aclsolverStatus_t aclsolverDnSgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);

aclsolverStatus_t aclsolverDnSgebrd(aclsolverHandle_t handle, int m, int n, float* A, int lda, float* D, float* E,
                                    float* tauq, float* taup, float* work, int lwork, int* devInfo);

aclsolverStatus_t aclsolverDnCgebrd_bufferSize(aclsolverHandle_t handle, int m, int n, int* lwork);

aclsolverStatus_t aclsolverDnCgebrd(aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex* A, int lda,
                                    float* D, float* E, aclsolverFloatComplex* tauq, aclsolverFloatComplex* taup,
                                    aclsolverFloatComplex* work, int lwork, int* devInfo);
```

## 参数与输出形状

支持 Ascend 950。矩阵为列主序。T 表示实数接口的 float 或复数接口的 aclsolverFloatComplex。需要读写的设备区间必须在当前设备上，容量足够、按元素对齐且互不重叠。

| 参数 | 方向 | 位置与类型 | 使用说明 |
| --- | --- | --- | --- |
| handle | 输入 | Host aclsolverHandle_t | 已创建并绑定流的句柄。 |
| m, n | 输入 | Host int | 矩阵行数和列数。 |
| lda | 输入 | Host int | 相邻列首地址间隔，至少 max(1,m) 个元素。 |
| A | 输入输出 | Device T | m×n 矩阵，返回紧凑反射向量。 |
| D, E | 输出 | Device float | 长度分别为 r 和 max(0,r−1)，r≤1 时 E 可为空。 |
| tauq, taup | 输出 | Device T | 各 r 个元素，分别对应左、右反射。 |
| work | 输入输出 | Device T | 长度为 lwork，查询结果为 0 时可为空。 |
| lwork | 输入输出 | Host int | 查询时传输出地址，执行时传元素数。 |
| devInfo | 输出 | Device int | 一个状态，空矩阵也写入 0。 |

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

调用方提供已绑定流的句柄和设备数组。对 4×2 矩阵做约化，d、e、q、p 分别分配 2、1、2、2 个元素。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t reduce(aclsolverHandle_t h, float* a, float* d, float* e,
                         float* q, float* p, int* info)
{
    int size = 0;
    auto status = aclsolverDnSgebrd_bufferSize(h, 4, 2, &size);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    return aclsolverDnSgebrd(h, 4, 2, a, 4, d, e, q, p, nullptr, size, info);
}
```
