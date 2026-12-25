# DnIRSParamsCreate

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

创建参数对象后，可设置迭代改进方法和迭代次数上限，也可调用 [aclsolverDnIRSParamsGetMaxIters](irs_params_get_max_iters.md) 查询总上限。设置外层或内层收敛容差前，须先调用 [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) 配置主精度和最低精度。
使用完毕后，调用 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

## 功能说明

在 Host 侧创建迭代改进求解器（IRS）的参数对象，并将对象指针写入 `*params`。

对象创建成功后，各参数具有以下初始值。

| 参数 | 初始值 | 设置接口 |
| --- | --- | --- |
| 主精度和最低精度 | `ACLSOLVER_PREC_NOT_SET` | [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) |
| 迭代改进方法 | `ACLSOLVER_IRS_REFINE_NOT_SET` | [aclsolverDnIRSParamsSetRefinementSolver](irs_params_set_refinement_solver.md) |
| 外层收敛容差 | 自动模式，创建参数对象时不计算具体容差值 | [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md) |
| 内层收敛容差 | `1e-4` | [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) |
| 总迭代次数上限 | `50` | [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md) |
| 内层迭代次数上限 | `50` | [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) |

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsCreate(aclsolverDnIRSParams_t *params);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输出 | 接收对象指针的可写 Host 变量地址，可传入栈变量的地址。调用前须将 `*params` 初始化为 `nullptr`。 |

**算子约束**

接口先检查输出地址，再读取 `*params`。若 `aclrtPointerGetAttributes` 查询失败或确认地址属于 Device，接口不解引用该指针。

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称、输出指针和 `*params`，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 创建参数对象并写入默认值。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `params` 为空或指向 Device 内存，或检查输出地址后发现 `*params` 非空。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | `aclrtPointerGetAttributes` 查询非空输出指针的属性失败。 |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 分配参数对象内存失败。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。
调用方将初始化为 `nullptr` 的 `aclsolverDnIRSParams_t` 变量传给示例函数。创建成功后，调用方负责在使用完毕后销毁对象。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t CreateParams(aclsolverDnIRSParams_t& params)
{
    return aclsolverDnIRSParamsCreate(&params);
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_create/ut/test_host_irs_params_create.py) 和 [C++ 测试用例](../../tests/irs_params_create/irs_params_create_test.cpp)。
