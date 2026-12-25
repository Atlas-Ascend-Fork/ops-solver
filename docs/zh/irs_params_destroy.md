# DnIRSParamsDestroy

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

参数对象由 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建。使用完毕后，调用本接口销毁对象。

## 功能说明

释放迭代改进求解器（IRS）参数对象占用的 Host 内存。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsDestroy(aclsolverDnIRSParams_t params);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |

**算子约束**

销毁成功后，原指针及其副本均不可再使用。接口按值接收指针，调用方应将原变量置空。

**调用实现**

本接口不调用 ACL 运行时，无需有效的 Context。即使已调用 `aclrtResetDevice` 或 `aclFinalize`，仍可释放尚未销毁的参数对象。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建仅检查 `params` 是否为空。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已释放参数对象。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |

## 调用示例

示例函数通过引用接收调用方的对象指针，仅在销毁成功后将其置空。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t DestroyParams(aclsolverDnIRSParams_t& params)
{
    const aclsolverStatus_t status = aclsolverDnIRSParamsDestroy(params);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        params = nullptr;
    }
    return status;
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_destroy/ut/test_host_irs_params_destroy.py) 和 [C++ 测试用例](../../tests/irs_params_destroy/irs_params_destroy_test.cpp)。
