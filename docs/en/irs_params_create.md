# DnIRSParamsCreate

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

After creation, configure the refinement method and iteration limits or read the total limit with [aclsolverDnIRSParamsGetMaxIters](irs_params_get_max_iters.md). Call [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) before setting either convergence tolerance. Call [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) after the last use of the object.

## Function Description

Creates an iterative refinement solver (IRS) parameter object in Host memory. The API writes the new object pointer to `*params` without running a numerical solve.

A new object has the following defaults.

| Parameter | Default | Setter |
| --- | --- | --- |
| Main and lowest precisions | `ACLSOLVER_PREC_NOT_SET` | [aclsolverDnIRSParamsSetSolverPrecisions](irs_params_set_solver_precisions.md) |
| Refinement method | `ACLSOLVER_IRS_REFINE_NOT_SET` | [aclsolverDnIRSParamsSetRefinementSolver](irs_params_set_refinement_solver.md) |
| Outer tolerance | Automatic. Creating the parameter object does not calculate a tolerance value. | [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md) |
| Inner tolerance | `1e-4` | [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) |
| Total iteration limit | `50` | [aclsolverDnIRSParamsSetMaxIters](irs_params_set_max_iters.md) |
| Inner iteration limit | `50` | [aclsolverDnIRSParamsSetMaxItersInner](irs_params_set_max_iters_inner.md) |

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsCreate(aclsolverDnIRSParams_t *params);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Output | Address of a writable Host variable of type `aclsolverDnIRSParams_t`. Initialize `*params` to null. A stack variable is valid. |

**Operator constraints**

The API checks the address in `params` with `aclrtPointerGetAttributes`. If the query fails or reports Device memory, the API returns without dereferencing the pointer. A failed call leaves the output unchanged.

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, then the device name, then the arguments. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | `*params` points to a new parameter object with the default settings. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `params` is null or points to Device memory, or `*params` is already non-null. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | `aclrtPointerGetAttributes` failed for the non-null output address `params`. |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | The API could not allocate the parameter object. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. Pass a Host variable initialized to `nullptr` by reference. After successful creation, the caller owns the object and must destroy it after use.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t CreateParams(aclsolverDnIRSParams_t& params)
{
    return aclsolverDnIRSParamsCreate(&params);
}
```

See the [Host tests](../../tests/irs_params_create/ut/test_host_irs_params_create.py) and [C++ test cases](../../tests/irs_params_create/irs_params_create_test.cpp) for this API.
