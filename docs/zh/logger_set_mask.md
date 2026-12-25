# 设置日志掩码（LoggerSetMask）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的最大级别通过[LoggerSetLevel](logger_set_level.md)设置；日志的输出方式见[LoggerSetCallback](logger_set_callback.md)、[LoggerSetFile](logger_set_file.md)和[LoggerOpenFile](logger_open_file.md)。

## 功能说明

设置日志掩码。只有掩码中对应的位已经置位的级别，其消息才会输出。掩码默认为0，此时所有级别的消息都不输出。

掩码位为aclsolverLogMask_t的枚举值，与日志级别的对应关系如下。

| 掩码位 | 枚举值 | 对应的日志级别 |
| --- | --- | --- |
| 1 | `ACLSOLVER_LOG_MASK_ERROR` | 1（Error） |
| 2 | `ACLSOLVER_LOG_MASK_TRACE` | 2（Trace） |
| 4 | `ACLSOLVER_LOG_MASK_HINTS` | 3（Hints） |
| 8 | `ACLSOLVER_LOG_MASK_INFO` | 4（Info） |
| 16 | `ACLSOLVER_LOG_MASK_API_TRACE` | 5（API Trace） |

多个掩码位可以按位或组合使用。例如，`ACLSOLVER_LOG_MASK_ERROR`与`ACLSOLVER_LOG_MASK_API_TRACE`按位或后，表示输出级别1和级别5的消息。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetMask(int mask);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| mask | 输入/host | 日志掩码，取值为上表中各掩码位按位或的结果。 |

## 约束与状态

掩码只决定哪些级别的消息可以输出。消息的输出还要求日志没有被强制关闭，并且消息的级别不高于通过[LoggerSetLevel](logger_set_level.md)设置的最大级别。

日志也可以通过环境变量`ACLSOLVERDN_LOG_MASK`设置掩码，规则见[LoggerSetLevel](logger_set_level.md)。

本接口不校验mask的取值，任何整数都返回`ACLSOLVER_STATUS_SUCCESS`；上表之外的位不影响日志输出。

## 返回值

`aclsolverDnLoggerSetMask`返回`aclsolverStatus_t`，始终为`ACLSOLVER_STATUS_SUCCESS`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 设置成功。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    将掩码设置为输出级别1和级别5的消息。

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR | ACLSOLVER_LOG_MASK_API_TRACE);
    ```
