# 关闭日志（LoggerForceDisable）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的输出条件见[LoggerSetLevel](logger_set_level.md)和[LoggerSetMask](logger_set_mask.md)；日志的输出方式见[LoggerSetCallback](logger_set_callback.md)、[LoggerSetFile](logger_set_file.md)和[LoggerOpenFile](logger_open_file.md)。

## 功能说明

关闭本次运行中的日志。调用后不再输出任何日志消息，之后通过日志接口进行的设置都不能重新开启日志。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerForceDisable(void);

```

## 参数说明

本接口没有参数。

## 约束与状态

本接口只影响日志消息的输出，不影响各个接口的返回值。

## 返回值

`aclsolverDnLoggerForceDisable`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 日志已关闭。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    关闭本次运行中的日志。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerForceDisable();
    ```
