# Log Mask Setup (LoggerSetMask)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The maximum log level is set through [LoggerSetLevel](logger_set_level.md); the output of log messages is described in [LoggerSetCallback](logger_set_callback.md), [LoggerSetFile](logger_set_file.md), and [LoggerOpenFile](logger_open_file.md).

## Function Description

Sets the log mask. Messages of a level are output only when the corresponding bit in the mask is set. The mask defaults to 0, in which case messages of all levels are not output.

The mask bits are values of the aclsolverLogMask_t enumeration and correspond to the log levels as follows.

| Mask Bit | Enumeration Value | Corresponding Log Level |
| --- | --- | --- |
| 1 | `ACLSOLVER_LOG_MASK_ERROR` | 1 (Error) |
| 2 | `ACLSOLVER_LOG_MASK_TRACE` | 2 (Trace) |
| 4 | `ACLSOLVER_LOG_MASK_HINTS` | 3 (Hints) |
| 8 | `ACLSOLVER_LOG_MASK_INFO` | 4 (Info) |
| 16 | `ACLSOLVER_LOG_MASK_API_TRACE` | 5 (API Trace) |

Multiple mask bits can be combined with bitwise OR. For example, the bitwise OR of `ACLSOLVER_LOG_MASK_ERROR` and `ACLSOLVER_LOG_MASK_API_TRACE` means that messages of level 1 and level 5 are output.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerSetMask(int mask);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| mask | Input/host | The log mask, as the bitwise OR of the mask bits in the table above. |

## Constraints and Status

The mask only determines the levels whose messages can be output. A message is also output only when logging is not forcibly disabled and the level of the message is not higher than the maximum level set through [LoggerSetLevel](logger_set_level.md).

The log mask can also be set through the environment variable `ACLSOLVERDN_LOG_MASK`; the rules are described in [LoggerSetLevel](logger_set_level.md).

This API does not validate mask: any integer value is accepted and `ACLSOLVER_STATUS_SUCCESS` is returned; bits other than those in the table have no effect on the output.

## Return Values

`aclsolverDnLoggerSetMask` returns `aclsolverStatus_t`, which is always `ACLSOLVER_STATUS_SUCCESS`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The setting succeeds. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Set the mask so that messages of level 1 and level 5 are output.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverDnLoggerSetMask(ACLSOLVER_LOG_MASK_ERROR | ACLSOLVER_LOG_MASK_API_TRACE);
    ```
