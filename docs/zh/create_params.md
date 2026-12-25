# 创建参数对象（CreateParams）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

创建后可通过[SetAdvOptions](set_adv_options.md)为参数对象配置算法；参数对象不再使用时，通过[DestroyParams](destroy_params.md)释放。

## 功能说明

创建通用（X前缀）接口使用的参数对象。参数对象创建后，各例程的算法均为默认值`ACLSOLVER_ALG_0`。

调用前无需初始化输出参数，其原有内容会被覆盖。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnCreateParams(aclsolverParams_t* params);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| params | 输出/host | 类型为aclsolverParams_t*的输出指针，用于接收创建的参数对象；必须指向可写的Host内存。 |

## 约束与状态

参数对象由调用方负责释放，释放接口为aclsolverDnDestroyParams。本接口只访问Host内存，不启动设备任务。

## 返回值

`aclsolverDnCreateParams`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 创建成功，参数对象已写入`*params`。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params为空指针，或者指向Device内存。 |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 内存分配失败。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    创建参数对象，并检查返回值。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverParams_t params = nullptr;
    aclsolverStatus_t status = aclsolverDnCreateParams(&params);
    ```

    参数对象使用完毕后，调用aclsolverDnDestroyParams释放。
