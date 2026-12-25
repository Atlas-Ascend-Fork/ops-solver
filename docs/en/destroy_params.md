# Parameter Object Destruction (DestroyParams)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

This API is used together with [CreateParams](create_params.md). After the parameter object is released, it can no longer be configured through [SetAdvOptions](set_adv_options.md).

## Function Description

Releases the parameter object created by aclsolverDnCreateParams.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnDestroyParams(aclsolverParams_t params);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| params | Input/host | The parameter object to be released, created by aclsolverDnCreateParams. |

## Constraints and Status

Only a parameter object created by aclsolverDnCreateParams and not yet released can be released. For any other pointer (including a parameter object that has already been released), the API returns an error without accessing the pointer.

After the parameter object is released, the pointer to it can no longer be used. This API only accesses host memory and does not launch device tasks.

## Return Values

`aclsolverDnDestroyParams` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The parameter object is released. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params is a null pointer, or is not a parameter object created by aclsolverDnCreateParams and not yet released. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Release the parameter object after it is no longer used, and check the return value.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverStatus_t status = aclsolverDnDestroyParams(params);
    ```
