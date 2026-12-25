# DnIRSParamsGetMaxIters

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

先调用 [aclsolverDnIRSParamsCreate](irs_params_create.md) 创建参数对象。调用 [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md) 可更改总上限。单独调用 [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) 不会改变本接口的查询结果。

## 功能说明

查询迭代改进求解器（IRS）配置的总迭代次数上限，并将其写入 `*maxIters`。新建对象的总上限为 50。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnIRSParamsGetMaxIters(aclsolverDnIRSParams_t params, int *maxIters);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `params` | 输入 | 已创建且尚未销毁的 IRS 参数对象。 |
| `maxIters` | 输出 | 接收总迭代次数上限的可写 Host `int` 变量地址，可传入栈变量的地址。 |

**算子约束**

总上限约束外层和内层迭代次数之和。若 `aclrtPointerGetAttributes` 查询失败或确认地址属于 Device，接口不解引用该指针。查询失败时输出值保持不变。

**调用实现**

先调用 `aclInit` 初始化 ACL，再调用 `aclrtSetDevice` 选择 Ascend 950 设备，或为调用线程设置有效的 Ascend 950 Context。
本接口在 Host 侧同步执行，无需创建 solver handle 或绑定 stream。

## 返回值

返回类型为 `aclsolverStatus_t`。非 Ascend 950 构建直接返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
Ascend 950 构建依次检查当前 Context、设备名称、`params` 和 `maxIters`，任一检查失败即返回相应状态码。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 已将总迭代次数上限写入 `*maxIters`。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标为其他架构，或 `aclrtGetSocName()` 返回空指针或不以 `Ascend950` 开头的设备名称。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` 调用失败或当前 Context 为空。 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `maxIters` 为空或指向 Device 内存。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | `aclrtPointerGetAttributes` 查询非空输出指针的属性失败。 |

## 调用示例

以下代码假设 ACL 已初始化且当前 Context 有效。
示例在查询成功后打印总上限。对于新建对象，输出为 `MaxIters = 50`。
使用完毕后，调用方须通过 [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) 释放对象。

```cpp
#include <cstdio>
#include "cann_ops_solver.h"

aclsolverStatus_t PrintMaxIters(aclsolverDnIRSParams_t params)
{
    int maxIters = 0;
    const aclsolverStatus_t status = aclsolverDnIRSParamsGetMaxIters(params, &maxIters);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        std::printf("MaxIters = %d\n", maxIters);
    }
    return status;
}
```

单元测试见 [Host 测试入口](../../tests/irs_params_get_max_iters/ut/test_host_irs_params_get_max_iters.py) 和 [C++ 测试用例](../../tests/irs_params_get_max_iters/irs_params_get_max_iters_test.cpp)。
