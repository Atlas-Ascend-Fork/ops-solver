# 设置日志级别（LoggerSetLevel）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志掩码通过[LoggerSetMask](logger_set_mask.md)设置；日志的输出方式见[LoggerSetCallback](logger_set_callback.md)、[LoggerSetFile](logger_set_file.md)和[LoggerOpenFile](logger_open_file.md)；关闭日志见[LoggerForceDisable](logger_force_disable.md)。

## 功能说明

设置日志的最大级别。高于该级别的消息不会输出。一条消息只有在级别不高于所设级别，并且日志掩码中包含该级别对应的位时才会输出。日志默认关闭。

级别取值为aclsolverLogLevel_t的枚举值，含义如下。

| 级别 | 枚举值 | 含义 |
| --- | --- | --- |
| 0 | `ACLSOLVER_LOG_LEVEL_OFF` | 日志关闭，为默认值。 |
| 1 | `ACLSOLVER_LOG_LEVEL_ERROR` | 只记录错误。 |
| 2 | `ACLSOLVER_LOG_LEVEL_TRACE` | 启动设备任务的调用记录其参数。 |
| 3 | `ACLSOLVER_LOG_LEVEL_HINTS` | 记录性能提示。 |
| 4 | `ACLSOLVER_LOG_LEVEL_INFO` | 记录库执行过程的一般信息。 |
| 5 | `ACLSOLVER_LOG_LEVEL_API_TRACE` | 接口调用记录其参数。 |

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetLevel(int level);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| level | 输入/host | 日志的最大级别，取值范围为0到5，含义见上表。 |

## 约束与状态

当前版本的库产生级别1和级别5的消息。参数对象接口和日志接口调用成功时记录级别5的消息；这些接口被拒绝的调用，以及经库内部公共错误上报函数上报的错误，记录为级别1的消息。该函数目前接收句柄管理接口和Cholesky类接口上报的错误；其余接口的报错不经过本日志。级别2、级别3和级别4当前没有消息来源。

未设置输出文件时，日志输出到标准输出。

日志也可以在进程启动前通过以下环境变量开启。

| 环境变量 | 含义 |
| --- | --- |
| `ACLSOLVERDN_LOG_LEVEL` | 日志的最大级别，取值范围为0到5。 |
| `ACLSOLVERDN_LOG_MASK` | 日志掩码，取值为[LoggerSetMask](logger_set_mask.md)中各掩码位按位或的结果，范围为0到31。 |
| `ACLSOLVERDN_LOG_FILE` | 日志输出文件的路径；路径中的第一个`%i`替换为进程号。 |

环境变量的使用规则如下。

- 级别和掩码只接受十进制数字；空值、超出上表范围，或含前导或尾随空白、正负号及其他字符时视为无效，日志保持关闭。
- 指定的文件无法打开，或者没有指定文件时，日志输出到标准输出。
- 通过环境变量指定的文件在创建时仅赋予当前用户读写权限。文件已存在时，只有在文件属于当前用户且是普通文件的情况下才追加写入；符号链接和非普通文件会被拒绝。
- 日志接口的设置优先于环境变量。
- 特权进程不读取这些环境变量。

调用[LoggerForceDisable](logger_force_disable.md)后，不能再通过本接口开启日志。

## 返回值

`aclsolverDnLoggerSetLevel`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 设置成功。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | level超出0到5的范围。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    将日志的最大级别设置为只记录错误。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    ```
