# 设置日志回调（LoggerSetCallback）

## 产品支持情况

本接口为 Host 接口，不依赖芯片架构，不区分产品。

## 上下游接口

日志的输出条件通过[LoggerSetLevel](logger_set_level.md)和[LoggerSetMask](logger_set_mask.md)设置；不使用回调时，日志写入通过[LoggerSetFile](logger_set_file.md)或[LoggerOpenFile](logger_open_file.md)设置的文件，未设置文件时写入标准输出。

## 功能说明

设置日志的回调函数。设置回调后，日志消息通过回调函数交付，不再写入文件；传入空指针表示取消回调，此后日志消息恢复为写入文件或标准输出。

回调函数的类型为aclsolverLoggerCallback_t，定义如下：

```cpp
typedef void (*aclsolverLoggerCallback_t)(int logLevel, const char* functionName, const char* message);
```

回调的三个参数含义如下。

| 参数 | 含义 |
| --- | --- |
| logLevel | 消息的日志级别，取值为1到5的整数。 |
| functionName | 产生该消息的接口名；经库内部公共错误上报函数上报的错误固定为aclsolver。 |
| message | 消息内容。 |

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetCallback(aclsolverLoggerCallback_t callback);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| callback | 输入/host | 日志回调函数，类型为aclsolverLoggerCallback_t；传入nullptr表示取消回调。 |

## 约束与状态

日志默认关闭。只有未被强制关闭、级别不高于所设级别，并且对应的掩码位已置位的消息才会交付给回调，详见[LoggerSetLevel](logger_set_level.md)。

回调在产生日志的线程上执行。替换或取消回调时，其他线程上已经开始执行的回调可能尚未结束，在这些回调结束之前，回调函数的代码必须保持有效。

message指针只在回调执行期间有效，回调如需保留消息内容，必须自行复制。

回调抛出的异常不会传递到库外，对应的消息改为写入文件或标准输出。

回调内部产生的日志直接写入文件或标准输出，不会再次调用回调。库在释放句柄资源期间产生的日志也直接写入文件或标准输出，不调用回调。

## 返回值

`aclsolverDnLoggerSetCallback`返回`aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 回调已设置，或者已取消。 |

## 调用示例

- Host测试用例：[test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py)。

- 核心调用步骤：

    定义回调函数，开启日志并设置回调。

    ```cpp
    #include <stdio.h>

    #include "cann_ops_solver.h"

    static void OnSolverLog(int logLevel, const char* functionName, const char* message)
    {
        printf("[%d][%s] %s\n", logLevel, functionName, message);
    }

    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerSetCallback(OnSolverLog);
    ```
