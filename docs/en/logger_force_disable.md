# Logging Disable (LoggerForceDisable)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

The output conditions of log messages are described in [LoggerSetLevel](logger_set_level.md) and [LoggerSetMask](logger_set_mask.md); the output of log messages is described in [LoggerSetCallback](logger_set_callback.md), [LoggerSetFile](logger_set_file.md), and [LoggerOpenFile](logger_open_file.md).

## Function Description

Disables logging for the entire run. After this API is called, no log message is output, and later settings made through the logging APIs cannot enable logging again.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnLoggerForceDisable(void);

```

## Parameter Description

This API has no parameters.

## Constraints and Status

This API only affects the output of log messages and does not affect the return values of any API.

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
