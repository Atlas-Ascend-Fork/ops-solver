# DnIRSParamsSetMaxItersInner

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

Create the object with [aclsolverDnIRSParamsCreate](irs_params_create.md). Check the total limit with [aclsolverDnIRSParamsGetMaxIters](irs_params_get_max_iters.md). To raise it before setting the inner limit, call [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md).

## Function Description

Sets the inner iteration limit for a two-level refinement method. The default is 50. Changing this setting leaves the total limit unchanged. Reducing the total below the inner limit later also reduces the inner limit.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetMaxItersInner(
    aclsolverDnIRSParams_t params, int maxItersInner);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `maxItersInner` | Input | Inner iteration limit. Accepts any `int` value, including zero and negative values, provided it does not exceed the current total limit. |

**Operator constraints**

Raise the total limit first if the desired inner limit exceeds it. If the call fails, the object retains its previous settings.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, `params`, and `maxItersInner` in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API set the inner limit. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | `maxItersInner` exceeds the current total limit. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Set the inner iteration limit to 10. This example assumes that the total limit is at least 10. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetMaxItersInner(aclsolverDnIRSParams_t params)
{
    return aclsolverDnIRSParamsSetMaxItersInner(params, 10);
}
```

See the [Host tests](../../tests/irs_params_set_max_iters_inner/ut/test_host_irs_params_set_max_iters_inner.py) and [C++ test cases](../../tests/irs_params_set_max_iters_inner/irs_params_set_max_iters_inner_test.cpp) for this API.
