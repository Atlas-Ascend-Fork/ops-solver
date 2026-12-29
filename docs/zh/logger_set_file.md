# 设置日志输出文件（LoggerSetFile）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的输出条件通过[LoggerSetLevel](logger_set_level.md)和[LoggerSetMask](logger_set_mask.md)设置；按路径打开日志文件见[LoggerOpenFile](logger_open_file.md)；通过回调接收日志见[LoggerSetCallback](logger_set_callback.md)。

## 功能说明

将日志的输出文件设置为调用方已经打开的文件。设置后，未设置回调时日志消息写入该文件，每条消息占一行；已通过aclsolverDnLoggerSetCallback设置回调时，日志消息交付给回调，不写入该文件。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetFile(FILE* file);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| file | 输入/host | 已经打开并且具有写权限的文件，类型为FILE*；不能为空指针。 |

## 约束与状态

文件由调用方管理。在日志输出被重新设置之前，或者进程结束之前，调用方必须保持文件处于打开状态；库不会关闭该文件。调用aclsolverDnLoggerForceDisable会清空本接口设置的流，并在写往该流的消息写完后返回，库不会关闭该文件。

文件必须是普通文件流（例如fopen的返回值），不能是带有自定义写函数的流。

日志默认关闭。只有未被强制关闭、级别不高于所设级别，并且对应的掩码位已置位的消息才会写入文件，详见[LoggerSetLevel](logger_set_level.md)。

调用本接口后，此前由aclsolverDnLoggerOpenFile打开的文件，或者由环境变量指定的日志文件会被库关闭。

本接口会等待仍在写入此前日志输出的消息写完后再返回，因此返回后调用方可以关闭此前的输出流。调用本接口时，调用方不应持有当前日志输出流的锁（例如已对标准输出调用flockfile），否则其他线程写入该流的日志无法完成，本接口会一直等待而不返回。

在特权进程中，文件不能来自不可信的来源。

## 返回值

`aclsolverDnLoggerSetFile`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 设置成功。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | file为空指针。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    打开日志文件，开启日志并设置输出文件。

    ```cpp
    #include <stdio.h>

    #include "cann_ops_solver.h"

    FILE* logFile = fopen("aclsolver.log", "w");
    if (logFile != nullptr) {
        aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
        aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
        aclsolverDnLoggerSetFile(logFile);
    }
    ```
