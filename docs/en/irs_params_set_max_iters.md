# DnIRSParamsSetMaxIters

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

Create the object with [aclsolverDnIRSParamsCreate](irs_params_create.md). Read the total limit with [aclsolverDnIRSParamsGetMaxIters](irs_params_get_max_iters.md). To set a smaller inner limit, call [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md).

## Function Description

Limits the sum of outer and inner iterations. A new parameter object has a total limit of 50. Lowering the total below the current inner limit also reduces the inner limit to the new total. Raising the total leaves the inner limit unchanged.

For example, changing the total from 50 to 30 on a new object sets both limits to 30. Raising the total back to 50 leaves the inner limit at 30.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetMaxIters(aclsolverDnIRSParams_t params, int maxIters);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `maxIters` | Input | Total iteration limit. Accepts any `int` value, including zero and negative values. |

**Operator constraints**

After a successful call, `aclsolverDnIRSParamsGetMaxIters` reads back the supplied value. The inner limit cannot exceed the configured total limit. If the call fails, the object retains its previous settings.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, and `params` in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API set the total limit and reduced the inner limit if needed. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Set the total iteration limit to 30. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetMaxIters(aclsolverDnIRSParams_t params)
{
    return aclsolverDnIRSParamsSetMaxIters(params, 30);
}
```

See the [Host tests](../../tests/irs_params_set_max_iters/ut/test_host_irs_params_set_max_iters.py) and [C++ test cases](../../tests/irs_params_set_max_iters/irs_params_set_max_iters_test.cpp) for this API.
