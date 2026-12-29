# DnXhetrf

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

先调用 [aclsolverDnXhetrf_bufferSize](xhetrf_buffer_size.md) 查询 Device 和 Host 工作区的字节数，再按查询结果准备工作区。

## 功能说明

对 $n \times n$ 厄米特不定矩阵 $A$ 进行原地分解。提供 `ipiv` 时，使用 Bunch-Kaufman 对角主元法。$P$ 表示主元交换确定的置换矩阵，$D$ 为含 $1 \times 1$ 或 $2 \times 2$ 对角块的块对角矩阵。

$$
P A P^{T} = \begin{cases}
L D L^{H}, & \mathrm{LOWER}, \\
U D U^{H}, & \mathrm{UPPER}.
\end{cases}
$$

$L$ 和 $U$ 分别为单位下三角和单位上三角矩阵。输入满足 $A=A^H$，其中 $H$ 表示共轭转置。对角线只使用实部，输出对角元素的虚部为零。

所选三角区域的对角线保存 $D$ 的对角元素。对于二阶块，紧邻对角线的对应位置也属于 $D$。其余位置保存三角因子的乘子。另一侧三角及列末尾的填充保持不变。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXhetrf(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    void* A,
    int64_t lda,
    int64_t* ipiv,
    aclsolverDataType_t computeType,
    void* bufferOnDevice,
    size_t workspaceInBytesOnDevice,
    void* bufferOnHost,
    size_t workspaceInBytesOnHost,
    int* info);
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
| `A` | 输入输出 | Device 侧列主序矩阵，至少包含 `lda * n` 个元素。计算结果覆盖所选三角。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `ipiv` | 输出 | Device 侧至少 `n` 个 `int64_t` 元素。传 `nullptr` 禁用主元选取，可能降低数值稳定性。 |
| `computeType` | 输入 | 计算类型，必须与 `dataTypeA` 相同。 |
| `bufferOnDevice` | 输入输出 | Device 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnDevice` | 输入 | Device 工作区实际字节数，不得小于查询值。 |
| `bufferOnHost` | 输入输出 | Host 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnHost` | 输入 | Host 工作区实际字节数，不得小于查询值。 |
| `info` | 输出 | Device 侧的一个 `int`，记录计算结果状态。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 |
| --- | --- | --- |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 |

当 `n = 0` 时，`A`、`ipiv` 和工作区可为空，仍须提供可写的 Device `info`，成功时 `info = 0`。

各缓冲区不得重叠。矩阵须按实分量大小对齐，FP32 为 4 字节，FP64 为 8 字节。`ipiv` 和 Host 工作区须按 8 字节对齐，`info` 须按 4 字节对齐。

**主元下标**

以下下标从 1 开始。C/C++ 代码中，`ipiv(i)` 对应 `ipiv[i - 1]`。禁用主元选取时仅使用一阶块。

| 主元记录 | 对角块和行列交换 |
| --- | --- |
| `ipiv(i) = k > 0` | 一阶块，交换第 `i` 和第 `k` 行及对应列。 |
| 下三角，`ipiv(i) = ipiv(i+1) = -k < 0` | 第 `i`、`i+1` 行构成二阶块，交换第 `i+1` 和第 `k` 行及对应列。 |
| 上三角，`ipiv(i-1) = ipiv(i) = -k < 0` | 第 `i-1`、`i` 行构成二阶块，交换第 `i-1` 和第 `k` 行及对应列。 |

**调用实现**

计算前通过 `aclsolverSetStream` 将非空计算流绑定到 `handle`。

FP32 复数在 AI Core 上异步计算。读取结果或释放缓冲区前，须同步计算流。FP64 复数在同步计算流后，通过 Host 工作区以双精度计算，结果写回 Device。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 接口调用成功。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 未绑定计算流，或参数对象、三角模式、尺寸、地址或工作区无效。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵数据类型不受支持，或计算类型与矩阵数据类型不一致。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 运行时尚未初始化。 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 任务执行、流同步或数据传输失败。 |

先检查接口返回值。调用成功后，须根据 Device 侧的 `info` 判断分解是否成功。若句柄为空、未绑定流或 `info` 地址无效，接口不写入 `info`。

| `info` | 含义 |
| --- | --- |
| `0` | 分解成功。 |
| `i > 0` | 第 `i` 个主元为零，`D(i,i) = 0`，下标从 1 开始。 |
| `-i < 0` | 若能写入 `info`，参数错误时记录第 `i` 个参数的位置，从 1 开始且不计 `handle`。 |

## 调用示例

以下示例使用默认参数和下三角存储。`a`、`pivots` 和 `info` 均为 Device 指针，FP32 分解的两个工作区均为 0 字节。若按列存储的 `a` 为 `[(0,0), (0,1), (0,-1), (0,0)]`，同步后 `info = 0`，`pivots` 为 `[-2, -2]`，表示一个二阶对角块。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t FactorLower(aclsolverHandle_t handle, void* a, int64_t* pivots, int* info)
{
    return aclsolverDnXhetrf(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, ACLSOLVER_C_32F,
                            a, 2, pivots, ACLSOLVER_C_32F, nullptr, 0, nullptr, 0, info);
}
```
