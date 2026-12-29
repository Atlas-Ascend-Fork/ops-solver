# 由双对角反射向量生成因子

## 功能说明

使用 [gebrd](gebrd.md) 输出的反射向量。m、n、k 非负，lda ≥ max(1,m)。A 将被覆盖，同时生成两侧因子时请分别复制输入。

- ACLSOLVER_SIDE_LEFT 使用 tauq，k 为原列数，m ≥ n ≥ min(m,k)，输出 Q 的前 n 列。
- ACLSOLVER_SIDE_RIGHT 使用 taup，k 为原行数，n ≥ m ≥ min(n,k)，输出 Pᴴ 的前 m 行。实数时为 P 的转置。

原地计算，工作区大小为 0，可传空 work。devInfo 是设备整数，成功写 0。空矩阵不访问数据。

## 函数原型

```cpp
aclsolverStatus_t aclsolverDnSorgbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                               int k, const float* A, int lda, const float* tau, int* lwork);

aclsolverStatus_t aclsolverDnSorgbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                    float* A, int lda, const float* tau, float* work, int lwork, int* devInfo);

aclsolverStatus_t aclsolverDnCungbr_bufferSize(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n,
                                               int k, const aclsolverFloatComplex* A, int lda,
                                               const aclsolverFloatComplex* tau, int* lwork);

aclsolverStatus_t aclsolverDnCungbr(aclsolverHandle_t handle, aclsolverSideMode_t side, int m, int n, int k,
                                    aclsolverFloatComplex* A, int lda, const aclsolverFloatComplex* tau,
                                    aclsolverFloatComplex* work, int lwork, int* devInfo);
```

## 参数与输出形状

支持 Ascend 950。矩阵为列主序。T 表示实数接口的 float 或复数接口的 aclsolverFloatComplex。需要读写的设备区间必须在当前设备上，容量足够、按元素对齐且互不重叠。

| 参数 | 方向 | 位置与类型 | 使用说明 |
| --- | --- | --- | --- |
| handle | 输入 | Host aclsolverHandle_t | 已创建并绑定流的句柄。 |
| m, n | 输入 | Host int | 矩阵行数和列数。 |
| lda | 输入 | Host int | 相邻列首地址间隔，至少 max(1,m) 个元素。 |
| side | 输入 | Host aclsolverSideMode_t | LEFT 生成 Q，RIGHT 生成 Pᴴ。 |
| k | 输入 | Host int | 生成 Q 时为原列数，生成 Pᴴ 时为原行数。 |
| A | 输入输出 | Device T | 保留原反射向量，按 m×n 输出大小分配。 |
| tau | 输入 | Device T | 至少 min(m,n,k) 个元素，k=0 时可为空。 |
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

调用方提供已绑定流的句柄和设备数组。使用 4×2 约化后的 A 和 tauq 生成 Q 的前两列。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t formQ(aclsolverHandle_t h, float* a, const float* q, int* info)
{
    int size = 0;
    auto side = ACLSOLVER_SIDE_LEFT;
    auto status = aclsolverDnSorgbr_bufferSize(h, side, 4, 2, 2, a, 4, q, &size);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    return aclsolverDnSorgbr(h, side, 4, 2, 2, a, 4, q, nullptr, size, info);
}
```
