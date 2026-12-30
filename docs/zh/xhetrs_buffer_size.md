# DnXhetrs_bufferSize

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

调用 [aclsolverDnXhetrs](xhetrs.md) 前，用相同的维度、数据类型和主元模式查询工作区大小。

## 功能说明

返回求解复 Hermitian 不定线性方程组所需的 Device 和 Host 工作区字节数。查询在 Host 侧同步执行，无需绑定流。查询不访问矩阵或主元数组的内容。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXhetrs_bufferSize(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    int64_t nrhs,
    aclsolverDataType_t dataTypeA,
    const void* A,
    int64_t lda,
    const int64_t* ipiv,
    aclsolverDataType_t dataTypeB,
    void* B,
    int64_t ldb,
    size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `handle` | 输入 | 通过 `aclsolverCreate` 创建的句柄。 |
| `params` | 输入 | 传入 `nullptr` 使用默认设置，或传入 [aclsolverDnCreateParams](create_params.md) 创建的有效参数对象。 |
| `uplo` | 输入 | `ACLSOLVER_FILL_MODE_LOWER` 选择下三角，`ACLSOLVER_FILL_MODE_UPPER` 选择上三角。 |
| `n` | 输入 | 系数矩阵的阶数，`n >= 0`。 |
| `nrhs` | 输入 | 右端项的列数，`nrhs >= 0`。 |
| `dataTypeA` | 输入 | 矩阵 `A` 的元素类型。 |
| `A` | 输入 | Device 矩阵地址，查询时可传 `nullptr`。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `ipiv` | 输入 | Device 主元数组地址。查询仅判断该地址是否为空。 |
| `dataTypeB` | 输入 | 矩阵 `B` 的元素类型，必须与 `dataTypeA` 相同。 |
| `B` | 输入 | Device 右端项地址，查询时可传 `nullptr`。 |
| `ldb` | 输入 | 相邻两列起始位置之间的元素数，须满足 `ldb >= max(1, n)`。 |
| `workspaceInBytesOnDevice` | 输出 | 可写的 Host 变量地址，接收 Device 工作区字节数。 |
| `workspaceInBytesOnHost` | 输出 | 可写的 Host 变量地址，接收 Host 工作区字节数。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 | Device 工作区（字节） | Host 工作区（字节） |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 | 0 | 0 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 | 0 | `16 * n * (n + 1) + p` |

`ipiv` 非空时，`p = 8 * n`，否则 `p = 0`。FP64 工作区容纳紧凑存放的分解结果、单列右端项和可选的主元下标，多列右端项共用同一段空间。

`n = 0` 或 `nrhs = 0` 时，两项输出均为 0。两个输出必须是不同的可写 Host 变量。矩阵和工作区的字节数须在 `PTRDIFF_MAX` 范围内。查询失败时不修改输出。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 两个工作区的字节数已写入输出变量。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 输入参数或输出地址无效，或字节数计算溢出。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵类型不受支持或两者不一致。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 运行时尚未初始化。 |

## 调用示例

查询二阶复数 FP64 系统的工作区。提供主元数组时，Device 返回 0 字节，Host 返回 112 字节。无主元时 Host 返回 96 字节。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QuerySolve(aclsolverHandle_t handle, const int64_t* pivots,
                             size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXhetrs_bufferSize(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, 3,
                                      ACLSOLVER_C_64F, nullptr, 2, pivots, ACLSOLVER_C_64F,
                                      nullptr, 2, &deviceBytes, &hostBytes);
}
```
