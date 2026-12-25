# Routine Algorithm Configuration (SetAdvOptions)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

A parameter object must be created through [CreateParams](create_params.md) before this API is used; the configuration result is intended for generic (X-prefixed) interfaces that read the parameter object, and no interface reads it in the current version of the library.

## Function Description

Selects the algorithm for one routine in the parameter object. The API accepts the following routine and algorithm combinations, and rejects any other combination.

| Routine (aclsolverFunction_t) | Selectable Algorithms (aclsolverAlgMode_t) |
| --- | --- |
| `ACLSOLVER_FUNC_GETRF` | `ACLSOLVER_ALG_0`, `ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_SYEVBATCHED` | `ACLSOLVER_ALG_0`, `ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_GESVD` | `ACLSOLVER_ALG_0`, `ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_GEEV` | `ACLSOLVER_ALG_0`, `ACLSOLVER_ALG_1` |
| `ACLSOLVER_FUNC_SYEVD` | `ACLSOLVER_ALG_0`, `ACLSOLVER_ALG_1`, `ACLSOLVER_ALG_2` |
| `ACLSOLVER_FUNC_POTRF` | `ACLSOLVER_ALG_0` |
| `ACLSOLVER_FUNC_GEQRF` | `ACLSOLVER_ALG_0` |

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnSetAdvOptions(aclsolverParams_t params, aclsolverFunction_t function,
    aclsolverAlgMode_t algo);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| params | Input/host | The parameter object, created by aclsolverDnCreateParams. |
| function | Input/host | The routine to be configured, with a value of the aclsolverFunction_t enumeration. |
| algo | Input/host | The algorithm selected for the routine, with a value of the aclsolverAlgMode_t enumeration. |

## Constraints and Status

The configuration result is stored in the parameter object and takes effect when a generic (X-prefixed) interface uses the parameter object. In the current version of the library, no generic interface reads this configuration, so the configuration result does not affect computation yet.

params cannot be a null pointer. This API only accesses host memory and does not launch device tasks.

## Return Values

`aclsolverDnSetAdvOptions` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The configuration succeeds, and the result is stored in the parameter object. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params is a null pointer, or is not a parameter object created by aclsolverDnCreateParams and not yet released, or the combination of function and algo is not accepted. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Select the algorithm for the LU factorization routine, and check the return value.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverStatus_t status = aclsolverDnSetAdvOptions(params, ACLSOLVER_FUNC_GETRF, ACLSOLVER_ALG_1);
    ```
