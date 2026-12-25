# DnIRSParamsSetSolverPrecisions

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

先调用 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建参数对象。将主精度设为实数或复数的 32F 或 64F 后，可调用 [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md) 和 [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) 设置外层和内层收敛容差。

## 功能说明

设置迭代改进求解器（IRS）的主精度和最低计算精度。新建对象的两项精度均未设置。接口仅在 Host 侧保存精度组合，不执行求解。设置成功不代表具体求解接口支持该精度组合。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetSolverPrecisions(
    aclsolverDnIRSParams_t params, aclsolverPrecType_t mainPrecision, aclsolverPrecType_t lowestPrecision);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |
| `mainPrecision` | 输入 | 求解器输入和输出的主精度，类型为 `aclsolverPrecType_t`。 |
| `lowestPrecision` | 输入 | 矩阵分解时允许的最低计算精度，类型为 `aclsolverPrecType_t`。 |

**算子约束**

接口原样记录两项精度，不校验组合。设置外层或内层容差时，仅检查主精度是否为实数或复数的 32F 或 64F，最低精度不影响该检查。设置精度失败时保留原有精度设置。

下表列出 [cuSOLVER 的 18 组求解精度搭配](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnirsparamssetsolverprecisions)，供迁移时参考。表外组合也能写入参数对象。

| `mainPrecision` | 求解时搭配的 `lowestPrecision` |
| --- | --- |
| `ACLSOLVER_PREC_R_64F` | `ACLSOLVER_PREC_R_64F`、`ACLSOLVER_PREC_R_32F`、`ACLSOLVER_PREC_R_16F`、`ACLSOLVER_PREC_R_16BF`、`ACLSOLVER_PREC_R_TF32` |
| `ACLSOLVER_PREC_R_32F` | `ACLSOLVER_PREC_R_32F`、`ACLSOLVER_PREC_R_16F`、`ACLSOLVER_PREC_R_16BF`、`ACLSOLVER_PREC_R_TF32` |
| `ACLSOLVER_PREC_C_64F` | `ACLSOLVER_PREC_C_64F`、`ACLSOLVER_PREC_C_32F`、`ACLSOLVER_PREC_C_16F`、`ACLSOLVER_PREC_C_16BF`、`ACLSOLVER_PREC_C_TF32` |
| `ACLSOLVER_PREC_C_32F` | `ACLSOLVER_PREC_C_32F`、`ACLSOLVER_PREC_C_16F`、`ACLSOLVER_PREC_C_16BF`、`ACLSOLVER_PREC_C_TF32` |

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称和 `params`，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已设置主精度和最低精度。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。示例创建参数对象，将主精度设为实数双精度，最低精度设为实数单精度，再设置外层容差，最后调用 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t ConfigureIRSParams()
{
    aclsolverDnIRSParams_t params = nullptr;
    auto status = aclsolverDnIRSParamsCreate(&params);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }

    status = aclsolverDnIRSParamsSetSolverPrecisions(params, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        status = aclsolverDnIRSParamsSetTol(params, 1e-8);
    }
    const auto destroyStatus = aclsolverDnIRSParamsDestroy(params);
    return status == ACLSOLVER_STATUS_SUCCESS ? destroyStatus : status;
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_set_solver_precisions/ut/test_host_irs_params_set_solver_precisions.py) 和 [C++ 测试用例](../../tests/irs_params_set_solver_precisions/irs_params_set_solver_precisions_test.cpp)。
