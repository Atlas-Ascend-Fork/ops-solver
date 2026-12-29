# DnCungtr_bufferSize

## 产品支持情况

| **产品**                          | **是否支持** |
| :------------------------------ | :------: |
| Atlas 200I/500 A2 推理产品          |     ×    |
| Atlas 推理系列产品                    |     ×    |
| Atlas 训练系列产品                    |     ×    |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |     ×    |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |     ×    |
| Ascend 950PR/Ascend 950DT       |     √    |

## 上下游接口

在调用 [aclsolverDnCungtr](cungtr.md) 前，用相同的 `uplo`、`n` 和 `lda` 查询工作区大小。

## 功能说明

返回存放一个 Householder 向量所需的 `aclsolverFloatComplex` 元素个数，即 `max(0, n - 1)`。在 Device 侧分配 `sizeof(aclsolverFloatComplex) * lwork` 字节。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnCungtr_bufferSize(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    int n,
    const aclsolverFloatComplex* A,
    int lda,
    const aclsolverFloatComplex* tau,
    int* lwork);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `handle` | 输入 | 通过 `aclsolverCreate` 创建的求解器句柄。 |
| `uplo` | 输入 | 取 `ACLSOLVER_FILL_MODE_LOWER` 或 `ACLSOLVER_FILL_MODE_UPPER`，与 Chetrd 使用的三角区域一致。 |
| `n` | 输入 | Q 的阶数，`n >= 0`。 |
| `A` | 输入 | Device 侧矩阵地址，查询时可传 `nullptr`。 |
| `lda` | 输入 | 列跨度，单位为元素个数，`lda >= max(1, n)`。 |
| `tau` | 输入 | Device 侧反射系数地址，查询时可传 `nullptr`。 |
| `lwork` | 输出 | Host 侧可写整数，查询失败时保持原值。 |

**算子约束**

矩阵字节数 `sizeof(aclsolverFloatComplex) * lda * n` 不得超出 `ptrdiff_t` 的范围。Host 输出按 `int` 自然对齐。

**调用实现**

初始化 ACL 上下文后，查询在 Host 侧同步执行，无需绑定流，也不读取 Device 数据。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 成功写入工作区元素个数。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 三角模式、尺寸、地址或字节数无效。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 句柄为空。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 未初始化 ACL 上下文。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |

## 调用示例

三阶矩阵需要 2 个元素，即 16 字节。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryQ(aclsolverHandle_t handle, int& lwork)
{
    return aclsolverDnCungtr_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, 3, nullptr, 3, nullptr, &lwork);
}
```
