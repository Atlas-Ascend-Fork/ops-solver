# 确定性模式（SetDeterministicMode / GetDeterministicMode）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

使用前需要通过[aclsolverCreate](../../include/cann_ops_solver.h)创建 handle。设置结果由`aclsolverDnGetDeterministicMode`查询，作用范围为该 handle 上调用的后续求解接口。

## 功能说明

`aclsolverDnSetDeterministicMode`设置 handle 的确定性模式，`aclsolverDnGetDeterministicMode`查询当前模式。

确定性模式用于描述同一输入、同一软硬件环境下重复执行时是否允许得到按位不同的结果：

- `ACLSOLVER_DETERMINISTIC_RESULTS`（1）：要求计算结果按位确定，这是新建 handle 的默认模式。
- `ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS`（2）：允许求解接口为提升性能采用非确定性计算，结果可能按位不同。

> 说明：当前版本该模式为预留配置——模式取值会被校验并保存在 handle 中、可通过`aclsolverDnGetDeterministicMode`查询，但暂无求解算子读取该配置，设置不会改变算子的计算行为与结果。后续算子接入非确定性计算路径时，将按该配置生效。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnSetDeterministicMode(aclsolverHandle_t handle,
                                                  aclsolverDeterministicMode_t mode);

aclsolverStatus_t aclsolverDnGetDeterministicMode(aclsolverHandle_t handle,
                                                  aclsolverDeterministicMode_t* mode);
```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| handle | 输入/host | 由`aclsolverCreate`创建的 solver handle。 |
| mode | 输入/host | 待设置的确定性模式，取值为`aclsolverDeterministicMode_t`的枚举值。 |
| mode | 输出/host | 接收当前确定性模式的 Host 指针，必须指向可写的 Host 内存。 |

## 约束与状态

- `mode`只接受`ACLSOLVER_DETERMINISTIC_RESULTS`和`ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS`，其他值返回`ACLSOLVER_STATUS_INVALID_VALUE`，handle 中原有的模式保持不变。
- 查询接口的`mode`不能为空指针，也不能指向 Device 内存；查询失败时不修改输出。
- 确定性模式保存在 handle 中，每个 handle 独立配置。

## 返回值

两个接口均返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 设置或查询成功。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | handle 为空指针。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 设置接口的`mode`为不支持的枚举值，或查询接口的`mode`为空指针/指向 Device 内存。 |

## 调用示例

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t status = aclsolverDnSetDeterministicMode(
    handle, ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS);

aclsolverDeterministicMode_t mode = ACLSOLVER_DETERMINISTIC_RESULTS;
status = aclsolverDnGetDeterministicMode(handle, &mode);
```

Host 测试用例见 [test_host_solver_handle.py](../../tests/common/test_host_solver_handle.py)。
