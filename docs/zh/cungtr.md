# DnCungtr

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

输入为单精度厄米矩阵经 Chetrd 三对角化后保存的反射向量和系数。先调用 [aclsolverDnCungtr_bufferSize](cungtr_buffer_size.md) 查询工作区大小。

## 功能说明

将反射向量所在的矩阵原地覆盖为完整的 $n \times n$ 酉矩阵 $Q$。每个反射子为 $H_i=I-\tau_i v_i v_i^{H}$。下标从 1 开始，$1 \le i < n$，$\tau_i$ 对应 `tau[i - 1]`。

| 三角模式 | 反射向量 | 乘积 |
| --- | --- | --- |
| LOWER | $v_i(i+1)=1$，其下方的元素取自 $A$ 的第 $i$ 列，其上方为零。 | $Q=H_1 H_2 \cdots H_{n-1}$ |
| UPPER | $v_i(i)=1$，其上方的元素取自 $A$ 的第 $i+1$ 列，其下方为零。 | $Q=H_{n-1} \cdots H_2 H_1$ |

计算不使用三对角元素。系数为零时，反射子为单位矩阵，无需读取对应向量。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnCungtr(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    int n,
    aclsolverFloatComplex* A,
    int lda,
    const aclsolverFloatComplex* tau,
    aclsolverFloatComplex* work,
    int lwork,
    int* devInfo);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `handle` | 输入 | 通过 `aclsolverCreate` 创建的求解器句柄。 |
| `uplo` | 输入 | 取 `ACLSOLVER_FILL_MODE_LOWER` 或 `ACLSOLVER_FILL_MODE_UPPER`，与 Chetrd 使用的三角区域一致。 |
| `n` | 输入 | Q 的阶数，`n >= 0`。 |
| `A` | 输入输出 | Device 侧列主序矩阵，共 `lda * n` 个元素。输出时前 `n` 行保存 Q，每列末尾的填充保持不变。 |
| `lda` | 输入 | 列跨度，单位为元素个数，`lda >= max(1, n)`。 |
| `tau` | 输入 | `n > 1` 时由 Chetrd 返回的 `n - 1` 个 Device 侧系数，计算后保持不变。 |
| `work` | 工作区 | Device 侧 `lwork` 个 `aclsolverFloatComplex` 元素。 |
| `lwork` | 输入 | 工作区元素个数，至少为 `max(0, n - 1)`。 |
| `devInfo` | 输出 | Device 侧可写整数。 |

**算子约束**

各缓冲区须位于当前 Device，按元素类型自然对齐且互不重叠。矩阵字节数不能超出 `ptrdiff_t` 的范围。`n = 1` 时生成 `[1]`。`n = 0` 时 `A` 可为空。这两种情况下 `tau` 和 `work` 均可为空，`lwork` 可传 0。始终需要提供 `devInfo`。

**调用实现**

通过 `aclsolverSetStream` 绑定非空计算流。非空矩阵在 AI Core 上异步计算。在 Host 侧读取结果或释放缓冲区前须同步该流。矩阵为空或参数错误且可写入 `devInfo` 时，接口会先同步该流再写入状态。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 接口调用成功。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 未绑定流，三角模式、尺寸或地址无效，缓冲区重叠或工作区不足。 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 任务下发、同步或状态传输失败。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 句柄为空。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 未初始化 ACL 上下文。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |

先检查接口返回值。调用成功后，同步流可读到 `devInfo = 0`。输入参数非法时，`devInfo = -i` 表示第 `i` 个参数有误，编号从 1 开始且不计 `handle`。若句柄无效、未绑定流或 `devInfo` 地址不可安全写入，接口不写入 `devInfo`。

## 调用示例

传入三阶矩阵按下三角三对角化后的 Device 数据、含两个元素的工作区及一个 Device 整数。调用成功后同步绑定的流，再查看 Q。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t FormLowerQ(aclsolverHandle_t handle, aclsolverFloatComplex* a, const aclsolverFloatComplex* tau,
                             aclsolverFloatComplex* work, int* devInfo)
{
    return aclsolverDnCungtr(handle, ACLSOLVER_FILL_MODE_LOWER, 3, a, 3, tau, work, 2, devInfo);
}
```
