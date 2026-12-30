# Deterministic Mode (SetDeterministicMode / GetDeterministicMode)

## Product Support

This is a Host API. It does not depend on the chip architecture or a specific product.

## Related APIs

Create the handle with [aclsolverCreate](../../include/cann_ops_solver.h). Query the stored setting with `aclsolverDnGetDeterministicMode`; it applies to subsequent solver calls made with the same handle.

## Function Description

`aclsolverDnSetDeterministicMode` sets the deterministic mode of a handle, and `aclsolverDnGetDeterministicMode` queries the current mode.

The mode describes whether repeated executions with the same input on the same hardware and software environment may produce bitwise different results:

- `ACLSOLVER_DETERMINISTIC_RESULTS` (1): require bitwise deterministic results. This is the default for a newly created handle.
- `ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS` (2): allow solver APIs to use non-deterministic computation for performance, so results may differ bitwise.

> Note: In the current version this mode is a reserved configuration. The value is validated and stored in the handle and can be queried with `aclsolverDnGetDeterministicMode`, but no solver API reads it yet, so the setting does not change any computation or result. Solver APIs will honor the mode once they introduce non-deterministic paths.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnSetDeterministicMode(aclsolverHandle_t handle,
                                                  aclsolverDeterministicMode_t mode);

aclsolverStatus_t aclsolverDnGetDeterministicMode(aclsolverHandle_t handle,
                                                  aclsolverDeterministicMode_t* mode);
```

## Parameters

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input/host | Solver handle created by `aclsolverCreate`. |
| mode | Input/host | Deterministic mode to set, as an `aclsolverDeterministicMode_t` value. |
| mode | Output/host | Host pointer that receives the current deterministic mode. It must point to writable Host memory. |

## Constraints and State

- `mode` accepts only `ACLSOLVER_DETERMINISTIC_RESULTS` and `ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS`. Other values return `ACLSOLVER_STATUS_INVALID_VALUE` and leave the stored mode unchanged.
- The `mode` output of the query API must not be null or point to Device memory. A failed query leaves the output unchanged.
- The deterministic mode is stored per handle and is configured independently for each handle.

## Return Value

Both APIs return `aclsolverStatus_t`:

| Return value | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The mode was set or queried successfully. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | The set API received an unsupported enum value, or the query API received a null `mode` or a Device pointer. |

## Invocation Example

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t status = aclsolverDnSetDeterministicMode(
    handle, ACLSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS);

aclsolverDeterministicMode_t mode = ACLSOLVER_DETERMINISTIC_RESULTS;
status = aclsolverDnGetDeterministicMode(handle, &mode);
```

See [test_host_solver_handle.py](../../tests/common/test_host_solver_handle.py) for the Host regression test.
