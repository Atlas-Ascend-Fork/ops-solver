# DnIRSParamsSetSolverPrecisions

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

Create the parameter object with [aclsolverDnIRSParamsCreate](irs_params_create.md). With a real or complex 32F or 64F main precision, use [aclsolverDnIRSParamsSetTol](irs_params_set_tol.md) and [aclsolverDnIRSParamsSetTolInner](irs_params_set_tol_inner.md) to set the outer and inner convergence tolerances.

## Function Description

Sets the main precision and the lowest permitted compute precision for iterative refinement. Both are initially unset. This Host API records the precision pair without running a solve. A successful call does not guarantee that a particular solver supports the pair.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnIRSParamsSetSolverPrecisions(
    aclsolverDnIRSParams_t params, aclsolverPrecType_t mainPrecision, aclsolverPrecType_t lowestPrecision);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `params` | Input | A live parameter object returned by `aclsolverDnIRSParamsCreate`. |
| `mainPrecision` | Input | Precision of the solver inputs and outputs, of type `aclsolverPrecType_t`. |
| `lowestPrecision` | Input | Lowest precision allowed during factorization, of type `aclsolverPrecType_t`. |

**Operator constraints**

This API stores both precisions without validating the pair. Both tolerance setters check only that the main precision is real or complex 32F or 64F. The lowest precision does not affect this check. A failed call leaves the precision settings unchanged.

For migration reference, the table lists the [18 precision pairs for cuSOLVER solves](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnirsparamssetsolverprecisions). This API also stores pairs outside the table.

| `mainPrecision` | `lowestPrecision` for cuSOLVER solves |
| --- | --- |
| `ACLSOLVER_PREC_R_64F` | `ACLSOLVER_PREC_R_64F`, `ACLSOLVER_PREC_R_32F`, `ACLSOLVER_PREC_R_16F`, `ACLSOLVER_PREC_R_16BF`, `ACLSOLVER_PREC_R_TF32` |
| `ACLSOLVER_PREC_R_32F` | `ACLSOLVER_PREC_R_32F`, `ACLSOLVER_PREC_R_16F`, `ACLSOLVER_PREC_R_16BF`, `ACLSOLVER_PREC_R_TF32` |
| `ACLSOLVER_PREC_C_64F` | `ACLSOLVER_PREC_C_64F`, `ACLSOLVER_PREC_C_32F`, `ACLSOLVER_PREC_C_16F`, `ACLSOLVER_PREC_C_16BF`, `ACLSOLVER_PREC_C_TF32` |
| `ACLSOLVER_PREC_C_32F` | `ACLSOLVER_PREC_C_32F`, `ACLSOLVER_PREC_C_16F`, `ACLSOLVER_PREC_C_16BF`, `ACLSOLVER_PREC_C_TF32` |

**Invocation implementation**

Initialize ACL with `aclInit`. Call `aclrtSetDevice` to select an Ascend 950 device or make a valid Ascend 950 context current on the calling thread.
The call runs synchronously on the Host. No solver handle or stream is required.

## Return Values

The return type is `aclsolverStatus_t`. A build for any target other than Ascend 950 immediately returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. An Ascend 950 build checks the current context, the device name, and `params` in that order. The first failed check determines the return value.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The object stores the new main and lowest precisions. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The build targets another architecture, or `aclrtGetSocName()` returns null or a name without the `Ascend950` prefix. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | `aclrtGetCurrentContext` fails or returns a null context on an Ascend 950 build. |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | `params` is null. |

## Invocation Example

The example assumes ACL is initialized and a valid Ascend 950 context is current. It creates a parameter object, sets real double precision as the main precision and real single precision as the lowest precision, then sets the outer tolerance. It calls [aclsolverDnIRSParamsDestroy](irs_params_destroy.md) to release the object.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t ConfigureIRSParams()
{
    aclsolverDnIRSParams_t params = nullptr;
    auto status = aclsolverDnIRSParamsCreate(&params);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }

    status = aclsolverDnIRSParamsSetSolverPrecisions(params, ACLSOLVER_PREC_R_64F, ACLSOLVER_PREC_R_32F);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        status = aclsolverDnIRSParamsSetTol(params, 1e-8);
    }
    const auto destroyStatus = aclsolverDnIRSParamsDestroy(params);
    return status == ACLSOLVER_STATUS_SUCCESS ? destroyStatus : status;
}
```

See the [Host tests](../../tests/irs_params_set_solver_precisions/ut/test_host_irs_params_set_solver_precisions.py) and [C++ test cases](../../tests/irs_params_set_solver_precisions/irs_params_set_solver_precisions_test.cpp) for this API.
