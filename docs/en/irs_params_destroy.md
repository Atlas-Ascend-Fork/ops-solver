# DnIRSParamsDestroy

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

Use this API after the last operation on an object created by [aclsolverDnIRSParamsCreate](irs_params_create.md).

## Function Description

Releases the Host memory owned by an iterative refinement solver (IRS) parameter object. The API receives the pointer by value, so it cannot clear the caller's variable.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsDestroy(aclsolverDnIRSParams_t params);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |

**Operator constraints**

After a successful call, set the caller's pointer to null. Do not use or destroy the released object again.

**Invocation implementation**

This API makes no ACL runtime calls and requires no current context. You can release a live object even after calling `aclrtResetDevice` or `aclFinalize`.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build only checks whether `params` is null.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API released the object. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |

## Invocation Example

Pass the live object by reference so the helper can clear the caller's variable after a successful release.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t DestroyParams(aclsolverDnIRSParams_t& params)
{
    const aclsolverStatus_t status = aclsolverDnIRSParamsDestroy(params);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        params = nullptr;
    }
    return status;
}
```

See the [Host tests](../../tests/irs_params_destroy/ut/test_host_irs_params_destroy.py) and [C++ test cases](../../tests/irs_params_destroy/irs_params_destroy_test.cpp) for this API.
