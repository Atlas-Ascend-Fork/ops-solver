# DnXhetrs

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

准备 aclsolverDnXhetrf 格式的非奇异分解结果，调用 [aclsolverDnXhetrs_bufferSize](xhetrs_buffer_size.md) 查询工作区，再按返回的字节数分配空间。

## 功能说明

使用复 Hermitian 不定矩阵的 Bunch-Kaufman 分解求解 $A X = B$。参数 `A` 存放已分解的因子。右端项 `B` 有 `n` 行、`nrhs` 列，求解完成后原地保存 $X$。

选择下三角时使用 $L D L^H$，选择上三角时使用 $U D U^H$。算法按分解顺序交换行并消去三角因子，求解 `D` 的一阶或二阶对角块，再按相反顺序回代并撤销行交换。回代使用共轭转置，分解结果中对角线的虚部不参与计算。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXhetrs(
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
| `n` | 输入 | 系数矩阵的阶数，`n >= 0`。 |
| `nrhs` | 输入 | 右端项的列数，`nrhs >= 0`。 |
| `dataTypeA` | 输入 | 矩阵 `A` 的元素类型。 |
| `A` | 输入 | 只读 Device 分解结果，按列主序存放，至少 `lda * n` 个元素。仅访问指定的三角部分。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `ipiv` | 输入 | 只读 Device 主元数组，包含 `n` 个 `int64_t` 下标。无主元分解时传 `nullptr`。 |
| `dataTypeB` | 输入 | 矩阵 `B` 的元素类型，必须与 `dataTypeA` 相同。 |
| `B` | 输入输出 | Device 列主序矩阵，至少 `ldb * nrhs` 个元素。各列末尾的填充保持不变。 |
| `ldb` | 输入 | 相邻两列起始位置之间的元素数，须满足 `ldb >= max(1, n)`。 |
| `bufferOnDevice` | 输入输出 | Device 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnDevice` | 输入 | Device 工作区实际字节数，不得小于查询值。 |
| `bufferOnHost` | 输入输出 | Host 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnHost` | 输入 | Host 工作区实际字节数，不得小于查询值。 |
| `info` | 输出 | 指向一个可写的 Device `int`，用于记录参数检查结果。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 |
| --- | --- | --- |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 |

`n = 0` 或 `nrhs = 0` 时，矩阵、主元和工作区可为空，仍须提供可写的 `info`。各缓冲区不得重叠。矩阵按实部分量的大小自然对齐，主元及 Host 工作区按 8 字节对齐，`info` 按 4 字节对齐。

**主元下标**

分解和求解必须使用同一三角部分及主元模式。下标从 1 开始。无主元时，每个对角块均为一阶，求解不交换行。

| 主元值 | 对角块及交换 |
| --- | --- |
| `ipiv(i) = k > 0` | 一阶块，交换第 `i` 行和第 `k` 行。 |
| 下三角，`ipiv(i) = ipiv(i+1) = -k` | 二阶块，交换第 `i+1` 行和第 `k` 行。 |
| 上三角，`ipiv(i-1) = ipiv(i) = -k` | 二阶块，交换第 `i-1` 行和第 `k` 行。 |

**调用实现**

先通过 `aclsolverSetStream` 绑定非空流。FP32 在 AI Core 上异步执行，读取结果或释放缓冲区前须同步该流。

FP64 先同步流。当 `n >= 32` 时，Device 使用多核打包 `A` 的指定三角部分，求解器按需分片传输至 Host 工作区。库内部最多使用 16 MiB 的临时显存。打包后的流同步失败时，接口返回执行失败，且不写回 `B`。若重试同步仍失败，库会保留该显存，避免释放设备可能仍在使用的缓冲区。`aclsolverDnXhetrs_bufferSize` 返回的工作区大小保持不变。若 `n < 32`、单列数据超过 16 MiB 或临时显存申请失败，则逐列传输指定三角部分。

Host 复用工作区的剩余空间分批求解 `B`，每批最多 32 列。`ldb = n` 时按批从 Device 读取并写回 `B`，`ldb > n` 时逐列传输前 `n` 个元素，保留列尾填充。Host 根据矩阵阶数、当前批次的有效列数和可用 CPU 核数选择串行计算，或使用最多 4 个线程并行求解独立的列。同一次调用的多个批次可复用工作线程。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 接口调用成功。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 流未绑定，或三角模式、维度、地址、工作区等参数无效。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵类型不受支持或两者不一致。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 运行时尚未初始化。 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 任务执行、流同步或数据传输失败。 |

先检查函数返回值，再读取 `info`。参数有效时写入 0。参数错误且输出地址可写时，`info = -i` 表示 `handle` 后第 `i` 个参数无效。主元内容检查在计算路径执行，若主元越界或负数未配对，则在调用成功后报告 `-8`，`B` 保持不变。求解前应检查分解是否成功，本接口不检测奇异性。

## 调用示例

以二阶复数 FP32 系统为例，`a`、`pivots`、`b` 和 `info` 均指向 Device 内存。若 `D` 的对角元为 0、非对角元为 1，`pivots = [-2, -2]`，则右端项 `[3, 5]` 在同步后变为 `[5, 3]`。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SolveLower(aclsolverHandle_t handle, const void* a, const int64_t* pivots,
                             void* b, int* info)
{
    return aclsolverDnXhetrs(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, 1, ACLSOLVER_C_32F,
                             a, 2, pivots, ACLSOLVER_C_32F, b, 2, nullptr, 0, nullptr, 0, info);
}
```
