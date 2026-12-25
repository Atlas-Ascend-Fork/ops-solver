# DnIRSParamsGetMaxIters

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Upstream and Downstream APIs

Create the object with [aclsolverDnIRSParamsCreate](irs_params_create.md). Use [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md) to change the total limit. Setting only the inner limit with [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) leaves the reported value unchanged.

## Function Description

Writes the configured total iteration limit to `*maxIters`. The limit applies to the sum of outer and inner iterations. A new object returns 50. The API does not report how many iterations a solve completed.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsGetMaxIters(aclsolverDnIRSParams_t params, int *maxIters);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `maxIters` | Output | Address of a writable Host `int` that receives the total limit. A stack variable is valid. |

**Operator constraints**

The API checks the address in `maxIters` with `aclrtPointerGetAttributes`. If the query fails or reports Device memory, the API returns without dereferencing the pointer. A failed call leaves the output unchanged.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, `params` and the remaining argument in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | `*maxIters` contains the configured total iteration limit. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `maxIters` is null or points to Device memory. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | `aclrtPointerGetAttributes` failed for the non-null output address `maxIters`. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Read the total limit into a local Host variable. For a new parameter object, the helper prints `MaxIters = 50`. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

```cpp
#include <cstdio>
#include "cann_ops_solver.h"

aclsolverStatus_t PrintMaxIters(aclsolverDnIRSParams_t params)
{
    int maxIters = 0;
    const aclsolverStatus_t status = aclsolverDnIRSParamsGetMaxIters(params, &maxIters);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        std::printf("MaxIters = %d\n", maxIters);
    }
    return status;
}
```

See the [Host tests](../../tests/irs_params_get_max_iters/ut/test_host_irs_params_get_max_iters.py) and [C++ test cases](../../tests/irs_params_get_max_iters/irs_params_get_max_iters_test.cpp) for this API.
