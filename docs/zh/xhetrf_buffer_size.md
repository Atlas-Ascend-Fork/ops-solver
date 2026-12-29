# DnXhetrf_bufferSize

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

调用 [aclsolverDnXhetrf](xhetrf.md) 前，用相同的输入参数查询工作区大小。

## 功能说明

返回厄米特不定矩阵分解所需的 Device 和 Host 工作区大小，单位均为字节。查询不读取或修改矩阵元素。

工作区大小取决于矩阵阶数、元素类型和主元模式。主元数组 `ipiv` 由调用方单独分配。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXhetrf_bufferSize(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    const void* A,
    int64_t lda,
    const int64_t* ipiv,
    aclsolverDataType_t computeType,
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
| `n` | 输入 | 矩阵阶数，`0 <= n <= INT_MAX`。 |
| `dataTypeA` | 输入 | 矩阵 `A` 的元素类型，支持下表中的两种复数类型。 |
| `A` | 输入 | Device 矩阵地址，查询时可传 `nullptr`。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `ipiv` | 输入 | Device 主元数组地址。查询仅根据指针是否为空区分选主元和无主元模式。 |
| `computeType` | 输入 | 计算类型，必须与 `dataTypeA` 相同。 |
| `workspaceInBytesOnDevice` | 输出 | 可写的 Host 变量地址，接收 Device 工作区字节数。 |
| `workspaceInBytesOnHost` | 输出 | 可写的 Host 变量地址，接收 Host 工作区字节数。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 | Device 工作区（字节） | Host 工作区（字节） |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 | 0 | 0 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 | 0 | `16 * n * n + p` |

`ipiv` 非空时，`p = 8 * n`，用于保存主元下标。`ipiv` 为空时，`p = 0`。查询与计算必须使用相同的主元模式。

当 `n = 0` 时，两个输出均为 0。即使某一工作区大小为 0，也要为两个结果分别提供有效的 Host 变量地址。矩阵和工作区的字节数均须在可表示范围内。

**调用实现**

在 Ascend 950 上初始化 ACL 并创建句柄后，即可在 Host 侧同步查询工作区大小。查询无需绑定计算流。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 两个工作区的字节数已写入输出变量。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 输入参数或输出地址无效，或字节数计算溢出。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵数据类型不受支持，或计算类型与矩阵数据类型不一致。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 运行时尚未初始化。 |

## 调用示例

查询二阶 FP64 厄米特矩阵分解的工作区。传入有效 Device 主元数组时，`deviceBytes = 0`，`hostBytes = 80`。若传入 `nullptr`，`hostBytes = 64`。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryFactors(aclsolverHandle_t handle, const int64_t* pivots,
                               size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXhetrf_bufferSize(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2,
                                       ACLSOLVER_C_64F, nullptr, 2, pivots, ACLSOLVER_C_64F,
                                       &deviceBytes, &hostBytes);
}
```
