# Parameter Object Creation (CreateParams)

## Product Support

This is a host-side API. It does not depend on the chip architecture and is not product-specific.

## Upstream and Downstream APIs

After creation, use [SetAdvOptions](set_adv_options.md) to configure the algorithm for the parameter object; when the parameter object is no longer used, release it through [DestroyParams](destroy_params.md).

## Function Description

Creates the parameter object used by the generic (X-prefixed) interfaces. After creation, the algorithm of every routine is the default value `ACLSOLVER_ALG_0`.

The output parameter does not need to be initialized before the call, and its previous content is overwritten.

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnCreateParams(aclsolverParams_t* params);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| params | Output/host | Output pointer of type aclsolverParams_t*, used to receive the created parameter object; must point to writable host memory. |

## Constraints and Status

The caller releases the parameter object through aclsolverDnDestroyParams. This API only accesses host memory and does not launch device tasks.

## Return Values

`aclsolverDnCreateParams` returns `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The parameter object is created and written to `*params`. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | params is a null pointer or points to device memory. |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Memory allocation fails. |

## Invocation Example

- Test case: [test_host_solver_params_logger.py](../../tests/common/test_host_solver_params_logger.py).

- Core invocation steps:

    Create the parameter object and check the return value.

    ```cpp
    #include "cann_ops_solver.h"

    aclsolverParams_t params = nullptr;
    aclsolverStatus_t status = aclsolverDnCreateParams(&params);
    ```

    After the parameter object is no longer used, release it through aclsolverDnDestroyParams.
