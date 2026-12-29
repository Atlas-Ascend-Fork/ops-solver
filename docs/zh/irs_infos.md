# IRS 结果信息接口（IRSInfos）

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

使用前需先通过 `aclInit`、`aclrtSetDevice` 或等价方式为调用线程设置有效的 Ascend 950 Context。
`aclsolverDnIRSInfosCreate` 创建对象后，可调用各查询接口读取迭代信息；使用完毕后通过
`aclsolverDnIRSInfosDestroy` 释放对象。本组参数对象接口见
[IRSParams](irs_params_create.md)。

## 功能说明

本组接口在 Host 侧管理迭代改进求解器（IRS）单次调用的结果信息对象。对象记录迭代次数
（`Niters`）、外层迭代次数（`OuterNiters`）、当次调用的迭代次数上限（`MaxIters`），以及
可选的残差收敛历史指针。

对象可由 IRS 求解器按单次调用写入结果：求解开始时会重置上一次结果并记录本次的
`MaxIters` 快照，请求残差历史时分配并持有 `(MaxIters+1, 2)` 的收敛历史矩阵，销毁对象时释放。

## 函数原型

```c
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnIRSInfosCreate(aclsolverDnIRSInfos_t* infos);
aclsolverStatus_t aclsolverDnIRSInfosDestroy(aclsolverDnIRSInfos_t infos);
aclsolverStatus_t aclsolverDnIRSInfosGetNiters(aclsolverDnIRSInfos_t infos, int* niters);
aclsolverStatus_t aclsolverDnIRSInfosGetOuterNiters(aclsolverDnIRSInfos_t infos, int* outerNiters);
aclsolverStatus_t aclsolverDnIRSInfosGetMaxIters(aclsolverDnIRSInfos_t infos, int* maxIters);
aclsolverStatus_t aclsolverDnIRSInfosRequestResidual(aclsolverDnIRSInfos_t infos);
aclsolverStatus_t aclsolverDnIRSInfosGetResidualHistory(aclsolverDnIRSInfos_t infos,
                                                        void** residualHistory);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见
[cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

## 参数说明

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `infos` | 输入/输出 | 由 `aclsolverDnIRSInfosCreate` 创建且尚未销毁的 IRS 结果对象。`Destroy` 之后不得再次使用。 |
| `niters` | 输出 | 可写 Host 变量地址，接收总迭代次数。 |
| `outerNiters` | 输出 | 可写 Host 变量地址，接收外层迭代次数。 |
| `maxIters` | 输出 | 可写 Host 变量地址，接收当次调用的迭代次数上限。 |
| `residualHistory` | 输出 | 可写 Host 变量地址，接收残差历史矩阵指针。 |

## 约束与状态

- 所有接口先检查运行环境：当前 Context 为空或获取失败返回 `ACLSOLVER_STATUS_NOT_INITIALIZED`；
  运行时 SoC 名称不以 `Ascend950` 开头或非 Ascend 950 构建返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`。
- `Create` 的输出地址为空或指向 Device 内存返回 `ACLSOLVER_STATUS_INVALID_VALUE`；
  `*infos` 非空返回 `ACLSOLVER_STATUS_INVALID_VALUE`；属性查询失败返回
  `ACLSOLVER_STATUS_INTERNAL_ERROR`；分配失败返回 `ACLSOLVER_STATUS_ALLOC_FAILED`。
  失败时不修改输出。
- `Destroy` 不依赖当前 Context，可在 `aclrtResetDevice` 或 `aclFinalize` 之后释放仍然有效的对象。
  传入空指针返回 `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED`。
- 查询接口的 `infos` 为空返回 `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED`（15）。
  `niters`、`outerNiters`、`maxIters`、`residualHistory` 为空或指向 Device 内存返回
  `ACLSOLVER_STATUS_INVALID_VALUE`，属性查询失败返回 `ACLSOLVER_STATUS_INTERNAL_ERROR`；
  查询失败时不修改输出。
- `GetResidualHistory` 在未调用 `RequestResidual` 时返回 `ACLSOLVER_STATUS_INVALID_VALUE`；
  调用之后返回 `ACLSOLVER_STATUS_SUCCESS`，尚无求解器写入历史时指针为 `nullptr`。
  求解器发布历史后，该指针由 `infos` 持有，在下一次求解或 `Destroy` 前有效。

## 返回值

返回类型为 `aclsolverStatus_t`：

| 返回值 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 操作成功。 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 缺少有效的当前 ACL Context。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 构建目标或运行时设备不是 Ascend 950。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 参数为空、指向 Device 内存、`*infos` 非空，或未请求残差历史。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 输出指针属性查询失败。 |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 对象内存分配失败。 |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | `infos` 为空（状态码 15）。 |

## 调用示例

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t RunIRSInfos()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    aclsolverStatus_t status = aclsolverDnIRSInfosCreate(&infos);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    int niters = 0;
    status = aclsolverDnIRSInfosGetNiters(infos, &niters);
    status = aclsolverDnIRSInfosRequestResidual(infos);
    void* history = nullptr;
    status = aclsolverDnIRSInfosGetResidualHistory(infos, &history);
    aclsolverDnIRSInfosDestroy(infos);
    return status;
}
```

Host 回归测试见 [test_host_irs_infos.py](../../tests/common/test_host_irs_infos.py)。
