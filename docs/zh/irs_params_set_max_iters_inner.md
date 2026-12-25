# DnIRSParamsSetMaxItersInner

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

先调用 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建参数对象。可先用 [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md) 设置总上限，或用 [aclsolverDnIRSParamsGetMaxIters](irs_params_get_max_iters.md) 查询当前总上限。

## 功能说明

设置迭代改进求解器（IRS）的内层迭代次数上限，初始值为 50。仅双层改进方法使用该参数。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetMaxItersInner(
    aclsolverDnIRSParams_t params, int maxItersInner);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |
| `maxItersInner` | 输入 | 内层迭代次数上限，类型为 `int`。只要不超过当前总上限，即可传入包括 0 和负数在内的任意整数。 |

**算子约束**

设置内层上限不改变总上限。设置失败时保留原有内层上限。若后续将总上限调低至小于内层上限，内层上限也会降至新的总上限。

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称、`params` 和 `maxItersInner`，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已更新内层迭代次数上限。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | `maxItersInner` 超过当前总上限。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。
示例假设总上限至少为 10，将内层上限设为 10。
使用完毕后，调用方须通过 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetMaxItersInner(aclsolverDnIRSParams_t params)
{
    return aclsolverDnIRSParamsSetMaxItersInner(params, 10);
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_set_max_iters_inner/ut/test_host_irs_params_set_max_iters_inner.py) 和 [C++ 测试用例](../../tests/irs_params_set_max_iters_inner/irs_params_set_max_iters_inner_test.cpp)。
