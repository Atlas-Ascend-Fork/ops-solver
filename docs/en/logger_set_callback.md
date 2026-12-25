# Logging Callback Setup (LoggerSetCallback)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The output conditions of log messages are set through [LoggerSetLevel](logger_set_level.md) and [LoggerSetMask](logger_set_mask.md); when no callback is used, log messages are written to the file set through [LoggerSetFile](logger_set_file.md) or [LoggerOpenFile](logger_open_file.md), or to the standard output when no file is set.

## Function Description

Sets the callback function of logging. After a callback is set, log messages are delivered through the callback function instead of being written to a file. Passing a null pointer removes the callback, after which log messages are written to a file or the standard output again.

The callback function is of type aclsolverLoggerCallback_t, defined as follows:

```cpp
typedef void (*aclsolverLoggerCallback_t)(int logLevel, const char* functionName, const char* message);
```

The three parameters of the callback are described as follows.

| Parameter | Description |
| --- | --- |
| logLevel | The log level of the message, an integer from 1 to 5. |
| functionName | The name of the API that produced the message; for errors passed to the common error reporting function inside the library it is the fixed name aclsolver. |
| message | The content of the message. |

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetCallback(aclsolverLoggerCallback_t callback);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| callback | Input/host | The logging callback function, of type aclsolverLoggerCallback_t; passing nullptr removes the callback. |

## Constraints and Status

Logging is off by default. A message is delivered to the callback only when logging is not forcibly disabled, the level of the message is not higher than the configured level, and the corresponding mask bit is set, see [LoggerSetLevel](logger_set_level.md).

The callback runs on the thread that produces the log message. When the callback is replaced or removed, a callback that has already started on another thread may not have finished, so the code of the callback function must remain valid until such calls finish.

The message pointer is valid only during the callback. If the message content needs to be retained, the callback must copy it.

An exception thrown by the callback does not propagate outside the library, and the corresponding message is written to the file or the standard output instead.

Log messages produced inside the callback are written directly to the file or the standard output and do not invoke the callback again. Log messages produced while the library releases the resources of a handle are also written directly to the file or the standard output without invoking the callback.

## Return Values

`aclsolverDnLoggerSetCallback` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The callback is set or removed. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Define the callback function, enable logging, and set the callback.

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
