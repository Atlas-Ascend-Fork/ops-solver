# Log Output File Opening (LoggerOpenFile)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The output conditions of log messages are set through [LoggerSetLevel](logger_set_level.md) and [LoggerSetMask](logger_set_mask.md); to use a file opened by the caller, see [LoggerSetFile](logger_set_file.md); to receive log messages through a callback, see [LoggerSetCallback](logger_set_callback.md).

## Function Description

Opens the log output file by path. The file is created if it does not exist, and its content is cleared if it exists. After the file is opened, log messages are written to it, with one message per line, when no callback is set; when a callback has been set through aclsolverDnLoggerSetCallback, log messages are delivered to the callback and are not written to it.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerOpenFile(const char* logFile);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| logFile | Input/host | The path of the log file, as a null-terminated string; cannot be a null pointer. |

## Constraints and Status

The file is managed by the library. When the log output is redirected by this API or by aclsolverDnLoggerSetFile, the library closes the file previously opened by this API.

Logging is off by default. A message is written to the file only when logging is not forcibly disabled, the level of the message is not higher than the configured level, and the corresponding mask bit is set, see [LoggerSetLevel](logger_set_level.md).

This API returns after the messages still being written to the previous log output have finished, so the caller may close the previous output stream once it returns. The caller must not hold the lock of the current log output stream (for example, after calling flockfile on standard output) when calling this API: a message that another thread is writing to that stream cannot finish, and this API then waits indefinitely.

In a privileged process, the path must not come from an untrusted source.

## Return Values

`aclsolverDnLoggerOpenFile` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The file is opened and set as the log output file. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | logFile is a null pointer. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The file cannot be opened. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Enable logging and open the log output file.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR);
    aclsolverDnLoggerOpenFile("aclsolver.log");
    ```
