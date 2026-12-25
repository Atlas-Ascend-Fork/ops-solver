# 销毁参数对象（DestroyParams）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

与[CreateParams](create_params.md)配对使用。参数对象释放后，不能再通过[SetAdvOptions](set_adv_options.md)配置。

## 功能说明

释放由aclsolverDnCreateParams创建的参数对象。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnDestroyParams(aclsolverParams_t params);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| params | 输入/host | 待释放的参数对象，由aclsolverDnCreateParams创建。 |

## 约束与状态

只能释放由aclsolverDnCreateParams创建且尚未释放的参数对象。传入其他指针时（包括已经释放过的参数对象），接口返回错误，不会访问该指针。

参数对象释放后，指向它的指针不能再使用。本接口只访问Host内存，不启动设备任务。

## 返回值

`aclsolverDnDestroyParams`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 释放成功。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params为空指针，或者不是由aclsolverDnCreateParams创建且尚未释放的参数对象。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    参数对象使用完毕后，释放该对象并检查返回值。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverStatus_t status = aclsolverDnDestroyParams(params);
    ```
