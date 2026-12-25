# DnIRSParamsSetTolInner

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

Create the object with [aclsolverDnIRSParamsCreate](irs_params_create.md), then call [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) to set the main and lowest precisions. Once the main precision is valid, you can set the inner tolerance without first selecting a two-level method with [aclsolverDnIRSParamsSetRefinementSolver](irs_params_set_refinement_solver.md). Set the outer tolerance separately with [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md).

## Function Description

Sets the convergence tolerance for the inner solver. The default is `1e-4`. Only two-level methods use this setting. The outer tolerance stays unchanged.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetTolInner(aclsolverDnIRSParams_t params, double val);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `val` | Input | Inner tolerance. Accepts any `double` value, including both signed zeros, negative values, positive and negative infinity, and NaN. |

**Operator constraints**

The main precision must be `ACLSOLVER_PREC_R_64F`, `ACLSOLVER_PREC_R_32F`, `ACLSOLVER_PREC_C_64F`, or `ACLSOLVER_PREC_C_32F`. The lowest precision does not affect this check.

The API stores `val` as supplied without checking its range or finiteness. If the call fails, the object retains its previous settings.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, `params`, and the main precision in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The object stores the new inner tolerance. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | The main precision is unset or is not one of the four types listed above. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Set the main and lowest precisions, then set the inner tolerance to `1e-4` for a two-level method. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetTolInner(aclsolverDnIRSParams_t params)
{
    const auto status = aclsolverDnIRSParamsSetSolverPrecisions(
        params, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    return aclsolverDnIRSParamsSetTolInner(params, 1e-4);
}
```

See the [Host tests](../../tests/irs_params_set_tol_inner/ut/test_host_irs_params_set_tol_inner.py) and [C++ test cases](../../tests/irs_params_set_tol_inner/irs_params_set_tol_inner_test.cpp) for this API.
