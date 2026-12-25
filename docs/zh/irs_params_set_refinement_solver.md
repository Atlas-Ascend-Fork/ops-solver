# DnIRSParamsSetRefinementSolver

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

先调用 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建参数对象。选择双层改进方法时，可通过 [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) 和 [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) 配置内层参数。

## 功能说明

设置迭代改进求解器（IRS）的改进方法。新建对象默认为 `ACLSOLVER_IRS_REFINE_NOT_SET`。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetRefinementSolver(
    aclsolverDnIRSParams_t params, aclsolverIRSRefinement_t solver);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |
| `solver` | 输入 | 迭代改进方法，类型为 `aclsolverIRSRefinement_t`，可选值见下表。 |

| `aclsolverIRSRefinement_t` 取值 | 含义 |
| --- | --- |
| `ACLSOLVER_IRS_REFINE_NOT_SET` | 将改进方法重置为未设置。 |
| `ACLSOLVER_IRS_REFINE_NONE` | 不进行迭代改进。 |
| `ACLSOLVER_IRS_REFINE_CLASSICAL` | 经典迭代改进。 |
| `ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES` | 外层采用经典迭代改进，内层采用广义最小残量法（GMRES）。 |
| `ACLSOLVER_IRS_REFINE_GMRES` | 使用 GMRES 进行迭代改进。 |
| `ACLSOLVER_IRS_REFINE_GMRES_GMRES` | 内外层均采用 GMRES。 |
| `ACLSOLVER_IRS_REFINE_GMRES_NOPCOND` | 使用不带预条件的 GMRES。 |

**算子约束**

传入 `ACLSOLVER_IRS_REFINE_NOT_SET` 可清除已有选择。设置失败时保留原有方法。

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称、`params` 和 `solver`，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已更新迭代改进方法。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | `solver` 不是表中列出的改进方法。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。
示例选择经典迭代改进作为外层方法，使用 GMRES 进行内层求解。
使用完毕后，调用方须通过 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetRefinementSolver(aclsolverDnIRSParams_t params)
{
    return aclsolverDnIRSParamsSetRefinementSolver(params, ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES);
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_set_refinement_solver/ut/test_host_irs_params_set_refinement_solver.py) 和 [C++ 测试用例](../../tests/irs_params_set_refinement_solver/irs_params_set_refinement_solver_test.cpp)。
