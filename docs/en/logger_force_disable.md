# Logging Disable (LoggerForceDisable)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The output conditions of log messages are described in [LoggerSetLevel](logger_set_level.md) and [LoggerSetMask](logger_set_mask.md); the output of log messages is described in [LoggerSetCallback](logger_set_callback.md), [LoggerSetFile](logger_set_file.md), and [LoggerOpenFile](logger_open_file.md).

## Function Description

Disables logging for the entire run. After this API is called, no new log message is accepted, and later settings made through the logging APIs cannot enable logging again.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerForceDisable(void);

```

## Parameter Description

This API has no parameters.

## Constraints and Status

This API disables log output and changes the behavior of the logging APIs while logging is forcibly disabled (for example, LoggerOpenFile returns success directly); it does not affect the return values of non-logging APIs.

After the call the logging callback is cleared, and the log file opened by aclsolverDnLoggerOpenFile or the environment is closed. A logging call that has already started in another thread may still invoke the old callback after this call returns. Messages being written to the file opened by aclsolverDnLoggerOpenFile or the environment, or to the stream set by aclsolverDnLoggerSetFile, finish before this call returns. Messages written to standard output are not waited for unless that stream was set by aclsolverDnLoggerSetFile. The caller must not hold the lock of the file or stream that is waited for (for example after flockfile on such a stream) while calling it: messages that other threads are writing to it cannot finish and the call does not return.

## Return Values

`aclsolverDnLoggerForceDisable` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | Logging is disabled. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Disable logging for the entire run.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerForceDisable();
    ```
