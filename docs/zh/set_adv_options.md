# 配置接口算法（SetAdvOptions）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

使用前需要先通过[CreateParams](create_params.md)创建参数对象；配置结果供读取参数对象的通用（X前缀）接口使用，当前版本的库中还没有接口读取该配置。

## 功能说明

为参数对象中的指定例程选择算法。接口接受的例程与算法组合如下，其他组合均被拒绝。

| 例程（aclsolverFunction_t） | 可选算法（aclsolverAlgMode_t） |
| --- | --- |
| `ACLSOLVER_FUNC_GETRF` | `ACLSOLVER_ALG_0`、`ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_SYEVBATCHED` | `ACLSOLVER_ALG_0`、`ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_GESVD` | `ACLSOLVER_ALG_0`、`ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_GEEV` | `ACLSOLVER_ALG_0`、`ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_SYEVD` | `ACLSOLVER_ALG_0`、`ACLSOLVER_ALG_1`、`ACLSOLVER_ALG_2` |
| `ACLSOLVER_FUNC_POTRF` | `ACLSOLVER_ALG_0` |
| `ACLSOLVER_FUNC_GEQRF` | `ACLSOLVER_ALG_0` |

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnSetAdvOptions(aclsolverParams_t params, aclsolverFunction_t function,
    aclsolverAlgMode_t algo);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| params | 输入/host | 参数对象，由aclsolverDnCreateParams创建。 |
| function | 输入/host | 要配置的例程，取值为aclsolverFunction_t的枚举值。 |
| algo | 输入/host | 为该例程选择的算法，取值为aclsolverAlgMode_t的枚举值。 |

## 约束与状态

配置结果保存在参数对象中，在通用（X前缀）接口使用该参数对象时生效。当前版本的库中还没有读取该配置的通用接口，配置结果暂不影响计算。

params不能为空指针。本接口只访问Host内存，不启动设备任务。

## 返回值

`aclsolverDnSetAdvOptions`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 配置成功，结果已保存到参数对象。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params为空指针，或者不是由aclsolverDnCreateParams创建且尚未释放的参数对象，或者function与algo的组合不被接受。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    为LU分解例程选择算法，并检查返回值。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverStatus_t status = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_1);
    ```
