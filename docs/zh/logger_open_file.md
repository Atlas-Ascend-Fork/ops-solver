# 打开日志输出文件（LoggerOpenFile）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的输出条件通过[LoggerSetLevel](logger_set_level.md)和[LoggerSetMask](logger_set_mask.md)设置；使用调用方自己打开的文件见[LoggerSetFile](logger_set_file.md)；通过回调接收日志见[LoggerSetCallback](logger_set_callback.md)。

## 功能说明

按路径打开日志输出文件。文件不存在时创建文件，文件已存在时清空文件内容。目标必须是普通文件：不跟随符号链接，FIFO 等其他类型的文件被拒绝。日志已被强制关闭时，传入非空路径直接返回成功，不创建也不清空文件；空指针和空字符串仍被拒绝。打开后，未设置回调时日志消息写入该文件，每条消息占一行；已通过aclsolverDnLoggerSetCallback设置回调时，日志消息交付给回调，不写入该文件。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerOpenFile(const char* logFile);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| logFile | 输入/host | 日志文件的路径，以空字符结尾的字符串；不能为空指针或空字符串。 |

## 约束与状态

文件由库管理。日志输出被本接口或者aclsolverDnLoggerSetFile重新设置时，以及调用aclsolverDnLoggerForceDisable时，库会关闭此前由本接口打开的文件。

日志默认关闭。只有未被强制关闭、级别不高于所设级别，并且对应的掩码位已置位的消息才会写入文件，详见[LoggerSetLevel](logger_set_level.md)。

本接口会等待仍在写入此前日志输出的消息写完后再返回，因此返回后调用方可以关闭此前的输出流。日志已被强制关闭时，本接口直接返回，不等待此前日志输出的消息。调用本接口时，调用方不应持有当前日志输出流的锁（例如已对标准输出调用flockfile），否则其他线程写入该流的日志无法完成，本接口会一直等待而不返回。

在特权进程中，路径不能来自不可信的来源。

## 返回值

`aclsolverDnLoggerOpenFile`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 文件已打开，并已设为日志的输出文件；日志已被强制关闭时，非空路径也返回成功，且不创建或清空文件。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | logFile为空指针或空字符串。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 文件无法打开，或不是普通文件（例如符号链接、FIFO）。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    开启日志，并打开日志输出文件。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerOpenFile("aclsolver.log");
    ```
