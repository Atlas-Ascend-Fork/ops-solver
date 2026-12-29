# 关闭日志（LoggerForceDisable）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的输出条件见[LoggerSetLevel](logger_set_level.md)和[LoggerSetMask](logger_set_mask.md)；日志的输出方式见[LoggerSetCallback](logger_set_callback.md)、[LoggerSetFile](logger_set_file.md)和[LoggerOpenFile](logger_open_file.md)。

## 功能说明

关闭本次运行中的日志。调用后不再接受新的日志消息，之后通过日志接口进行的设置都不能重新开启日志。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerForceDisable(void);

```

## 参数说明

本接口没有参数。

## 约束与状态

本接口关闭日志输出，并改变日志接口在强制关闭后的行为（例如[LoggerOpenFile](logger_open_file.md)直接返回成功）；不影响非日志接口的返回值。

调用后，日志回调被清空；此前由aclsolverDnLoggerOpenFile或环境变量打开的日志文件会被关闭。其他线程中已经开始的一次日志调用，可能在本接口返回后才调用旧回调。写往aclsolverDnLoggerOpenFile或环境变量打开的日志文件，以及aclsolverDnLoggerSetFile设置的流的消息，在本接口返回前写完；写往标准输出的消息不等待，除非该流是通过aclsolverDnLoggerSetFile设置的。调用本接口时，调用方不能持有需要等待的文件或流的锁（例如已经对该流调用flockfile），否则写往该流的消息无法完成，本接口也不会返回。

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
