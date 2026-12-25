# DnIRSParamsSetRefinementSolver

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

Create the object with [aclsolverDnIRSParamsCreate](irs_params_create.md). Use [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) and [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) to configure the inner solver for a two-level method.

## Function Description

Selects the iterative refinement method. Use `ACLSOLVER_IRS_REFINE_NOT_SET` to restore the initial unset state or `ACLSOLVER_IRS_REFINE_NONE` to disable refinement.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetRefinementSolver(
    aclsolverDnIRSParams_t params, aclsolverIRSRefinement_t solver);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `solver` | Input | One of the `aclsolverIRSRefinement_t` values listed below. |

| `aclsolverIRSRefinement_t` value | Meaning |
| --- | --- |
| `ACLSOLVER_IRS_REFINE_NOT_SET` | Reset the method to the unset state. |
| `ACLSOLVER_IRS_REFINE_NONE` | Disable iterative refinement. |
| `ACLSOLVER_IRS_REFINE_CLASSICAL` | Classical iterative refinement. |
| `ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES` | Classical outer refinement with an inner generalized minimal residual (GMRES) solver. |
| `ACLSOLVER_IRS_REFINE_GMRES` | GMRES refinement. |
| `ACLSOLVER_IRS_REFINE_GMRES_GMRES` | GMRES at both levels. |
| `ACLSOLVER_IRS_REFINE_GMRES_NOPCOND` | GMRES without preconditioning. |

**Operator constraints**

Use one of the listed enumeration values. If the call fails, the object retains its previous settings.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, `params` and the remaining argument in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The object stores the selected refinement method. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | `solver` is outside the supported set. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Select classical refinement with an inner GMRES solver. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SetRefinementSolver(aclsolverDnIRSParams_t params)
{
    return aclsolverDnIRSParamsSetRefinementSolver(params, ACLSOLVER_IRS_REFINE_CLASSICAL_GMRES);
}
```

See the [Host tests](../../tests/irs_params_set_refinement_solver/ut/test_host_irs_params_set_refinement_solver.py) and [C++ test cases](../../tests/irs_params_set_refinement_solver/irs_params_set_refinement_solver_test.cpp) for this API.
