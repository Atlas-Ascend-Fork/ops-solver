# DnIRSParamsSetTolInner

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

先调用 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建参数对象，再调用 [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) 设置主精度和最低精度。主精度满足要求后即可设置内层收敛容差，无需先调用 [aclsolverDnIRSParamsSetRefinementSolver](irs_params_set_refinement_solver.md) 选择双层改进方法。外层收敛容差由 [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md) 单独设置。

## 功能说明

设置迭代改进求解器（IRS）的内层收敛容差，初始值为 `1e-4`。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetTolInner(aclsolverDnIRSParams_t params, double val);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |
| `val` | 输入 | 内层收敛容差。可传入任意 `double` 值，包括正零、负零、负数、正负无穷和 NaN。 |

**算子约束**

主精度须为 `ACLSOLVER_PREC_R_64F`、`ACLSOLVER_PREC_R_32F`、`ACLSOLVER_PREC_C_64F` 或 `ACLSOLVER_PREC_C_32F`。最低精度不影响此项检查。

接口原样保存 `val`，不检查取值范围或有限性。仅双层改进方法使用内层容差，修改内层容差不影响外层容差。设置失败时保留原有内层容差。

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称、`params` 和主精度，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已更新内层收敛容差。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 主精度未设置，或主精度不属于上述四种类型。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。
示例先设置主精度和最低精度，再将内层收敛容差设为 `1e-4`。
使用完毕后，调用方须通过 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetTolInner(aclsolverDnIRSParams_t params)
{
    const auto status = aclsolverDnIRSParamsSetSolverPrecisions(
        params, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return aclsolverDnIRSParamsSetTolInner(params, 1e-4);
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_set_tol_inner/ut/test_host_irs_params_set_tol_inner.py) 和 [C++ 测试用例](../../tests/irs_params_set_tol_inner/irs_params_set_tol_inner_test.cpp)。
