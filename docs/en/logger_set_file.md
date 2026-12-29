# Log Output File Setup (LoggerSetFile)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The output conditions of log messages are set through [LoggerSetLevel](logger_set_level.md) and [LoggerSetMask](logger_set_mask.md); to open a log file by path, see [LoggerOpenFile](logger_open_file.md); to receive log messages through a callback, see [LoggerSetCallback](logger_set_callback.md).

## Function Description

Sets the log output file to a file already opened by the caller. After the setting, log messages are written to this file, with one message per line, when no callback is set; when a callback has been set through aclsolverDnLoggerSetCallback, log messages are delivered to the callback and are not written to this file.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetFile(FILE* file);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| file | Input/host | A file that is already open and writable, of type FILE*; cannot be a null pointer. |

## Constraints and Status

The file is managed by the caller. The caller must keep the file open until the log output is redirected again or the process ends; the library never closes the file. Calling aclsolverDnLoggerForceDisable clears the stream set by this API and returns after messages being written to it have finished; the library does not close the file.

The file must be an ordinary file stream (for example, the return value of fopen) and cannot be a stream with user-defined write functions.

Logging is off by default. A message is written to the file only when logging is not forcibly disabled, the level of the message is not higher than the configured level, and the corresponding mask bit is set, see [LoggerSetLevel](logger_set_level.md).

After this API is called, the file previously opened by aclsolverDnLoggerOpenFile or specified by the environment variable is closed by the library.

This API returns after the messages still being written to the previous log output have finished, so the caller may close the previous output stream once it returns. The caller must not hold the lock of the current log output stream (for example, after calling flockfile on standard output) when calling this API: a message that another thread is writing to that stream cannot finish, and this API then waits indefinitely.

In a privileged process, the file must not come from an untrusted source.

## Return Values

`aclsolverDnLoggerSetFile` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The setting succeeds. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | file is a null pointer. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Open a log file, enable logging, and set the log output file.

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
