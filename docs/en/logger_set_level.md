# Log Level Setup (LoggerSetLevel)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The log mask is set through [LoggerSetMask](logger_set_mask.md); the output of log messages is described in [LoggerSetCallback](logger_set_callback.md), [LoggerSetFile](logger_set_file.md), and [LoggerOpenFile](logger_open_file.md); to disable logging, see [LoggerForceDisable](logger_force_disable.md).

## Function Description

Sets the maximum log level. Messages above this level are not output. A message is output only when its level is not higher than the configured level and the log mask contains the bit corresponding to the level. Logging is off by default.

The level is a value of the aclsolverLogLevel_t enumeration, with the following meanings.

| Level | Enumeration Value | Meaning |
| --- | --- | --- |
| 0 | `ACLSOLVER_LOG_LEVEL_OFF` | Logging is disabled, which is the default value. |
| 1 | `ACLSOLVER_LOG_LEVEL_ERROR` | Only errors are logged. |
| 2 | `ACLSOLVER_LOG_LEVEL_TRACE` | Calls that launch device tasks log their parameters. |
| 3 | `ACLSOLVER_LOG_LEVEL_HINTS` | Performance hints are logged. |
| 4 | `ACLSOLVER_LOG_LEVEL_INFO` | General information about the library execution is logged. |
| 5 | `ACLSOLVER_LOG_LEVEL_API_TRACE` | API calls log their parameters. |

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetLevel(int level);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| level | Input/host | The maximum log level, in the range from 0 to 5; see the table above for the meanings. |

## Constraints and Status

The current version of the library produces messages of level 1 and level 5. A successful call of the parameter object APIs or the logging APIs is logged as a level 5 message; a rejected call of these APIs and an error passed to the common error reporting function inside the library are logged as level 1 messages. That function currently receives the errors reported by the handle management APIs and by the Cholesky-family routines; errors of the remaining APIs do not go through this logger. Levels 2, 3 and 4 currently have no source of messages.

When no output file is set, log messages are written to the standard output.

Logging can also be enabled before the process starts through the following environment variables.

| Environment Variable | Meaning |
| --- | --- |
| `ACLSOLVERDN_LOG_LEVEL` | The maximum log level, in the range from 0 to 5. |
| `ACLSOLVERDN_LOG_MASK` | The log mask, as the bitwise OR of the mask bits described in [LoggerSetMask](logger_set_mask.md), in the range from 0 to 31. |
| `ACLSOLVERDN_LOG_FILE` | The path of the log output file; the first `%i` in the path is replaced with the process id. |

The environment variables follow these rules.

- The level and the mask accept only decimal digits; an empty value, a value outside the range above, leading or trailing whitespace, a sign, or any other character makes the value invalid and leaves logging off.
- Log messages are written to the standard output when the specified file cannot be opened or no file is specified.
- A file specified through the environment variables is created readable and writable by the current user only. When the file already exists, messages are appended only if the file belongs to the current user and is a regular file; symbolic links and other non-regular files are rejected.
- Settings made through the logging APIs take precedence over the environment variables.
- A privileged process does not read these environment variables.

After [LoggerForceDisable](logger_force_disable.md) is called, logging cannot be enabled again through this API.

## Return Values

`aclsolverDnLoggerSetLevel` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The setting succeeds. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | level is outside the range from 0 to 5. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Set the maximum log level so that only errors are logged.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetLevel(ACLSOLVER_LOG_LEVEL_ERROR);
    ```
