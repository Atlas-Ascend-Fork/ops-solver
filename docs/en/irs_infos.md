# IRS Result Infos APIs

## Product Support

| **Product** | **Supported** |
| :------------------------------ | :------: |
| Atlas 200I/500 A2 inference products | × |
| Atlas inference series products | × |
| Atlas training series products | × |
| Atlas A3 training series products/Atlas A3 inference series products | × |
| Atlas A2 training series products/Atlas A2 inference series products | × |
| Ascend 950PR/Ascend 950DT | √ |

## Related APIs

Initialize ACL and select an Ascend 950 device (or set an effective Ascend 950 Context on the
calling thread) before use. `aclsolverDnIRSInfosCreate` creates the object; the query APIs read its
results; `aclsolverDnIRSInfosDestroy` releases it. The parameter object APIs are documented in
[IRSParams](./irs_params_create.md).

## Function Description

These Host APIs manage the result object of one iterative refinement solver (IRS) call. The object
holds the total iteration count (`Niters`), the outer iteration count (`OuterNiters`), the iteration
limit used by the call (`MaxIters`), and an optional residual convergence history pointer.

An IRS solver records one result per call: starting a solve resets the previous result and
snapshots the `MaxIters` of that call, requests for residual history allocate and own the
`(MaxIters+1, 2)` convergence history matrix, and destroying the object releases it.

## Function Prototype

```c
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverDnIRSInfosCreate(aclsolverDnIRSInfos_t* infos);
aclsolverStatus_t aclsolverDnIRSInfosDestroy(aclsolverDnIRSInfos_t infos);
aclsolverStatus_t aclsolverDnIRSInfosGetNiters(aclsolverDnIRSInfos_t infos, int* niters);
aclsolverStatus_t aclsolverDnIRSInfosGetOuterNiters(aclsolverDnIRSInfos_t infos, int* outerNiters);
aclsolverStatus_t aclsolverDnIRSInfosGetMaxIters(aclsolverDnIRSInfos_t infos, int* maxIters);
aclsolverStatus_t aclsolverDnIRSInfosRequestResidual(aclsolverDnIRSInfos_t infos);
aclsolverStatus_t aclsolverDnIRSInfosGetResidualHistory(aclsolverDnIRSInfos_t infos,
                                                        void** residualHistory);
```

Declarations are in [cann_ops_solver.h](../../include/cann_ops_solver.h); types are in
[cann_ops_solver_common.h](../../include/cann_ops_solver_common.h).

## Parameters

| Parameter | Direction | Description |
| --- | --- | --- |
| `infos` | Input/Output | Live IRS result object created by `aclsolverDnIRSInfosCreate`. Do not use or destroy it twice. |
| `niters` | Output | Writable Host address receiving the total iteration count. |
| `outerNiters` | Output | Writable Host address receiving the outer iteration count. |
| `maxIters` | Output | Writable Host address receiving the iteration limit of the call. |
| `residualHistory` | Output | Writable Host address receiving the residual history matrix pointer. |

## Constraints and State

- Every API checks the environment first: a missing current Context returns
  `ACLSOLVER_STATUS_NOT_INITIALIZED`; a non-Ascend 950 build or runtime SoC not starting with
  `Ascend950` returns `ACLSOLVER_STATUS_ARCH_MISMATCH`.
- `Create` rejects a null or Device output address with `ACLSOLVER_STATUS_INVALID_VALUE`, rejects a
  non-null `*infos` with `ACLSOLVER_STATUS_INVALID_VALUE`, reports a failed pointer attribute query as
  `ACLSOLVER_STATUS_INTERNAL_ERROR`, and reports allocation failure as
  `ACLSOLVER_STATUS_ALLOC_FAILED`. Outputs are unchanged on failure.
- `Destroy` does not require a current Context and can release a live object after `aclrtResetDevice`
  or `aclFinalize`. A null pointer returns `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED`.
- A query with a null `infos` returns `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` (15). Null or
  Device output addresses return `ACLSOLVER_STATUS_INVALID_VALUE`; a failed pointer attribute query
  returns `ACLSOLVER_STATUS_INTERNAL_ERROR`. Failed queries leave the output unchanged.
- `GetResidualHistory` returns `ACLSOLVER_STATUS_INVALID_VALUE` when
  `aclsolverDnIRSInfosRequestResidual` has not been called. After the request it returns
  `ACLSOLVER_STATUS_SUCCESS` and writes `nullptr` until a solver publishes history. Once
  published, the pointer is owned by `infos` and remains valid until the next solve or `Destroy`.

## Return Value

All APIs return `aclsolverStatus_t`:

| Return value | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | Operation succeeded. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | No valid current ACL Context. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Build target or runtime device is not Ascend 950. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Null or Device argument, non-empty `*infos`, or residual history not requested. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Output pointer attribute query failed. |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Object allocation failed. |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | `infos` is null (status code 15). |

## Invocation Example

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t RunIRSInfos()
{
    aclsolverDnIRSInfos_t infos = nullptr;
    aclsolverStatus_t status = aclsolverDnIRSInfosCreate(&infos);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return status;
    }
    int niters = 0;
    status = aclsolverDnIRSInfosGetNiters(infos, &niters);
    status = aclsolverDnIRSInfosRequestResidual(infos);
    void* history = nullptr;
    status = aclsolverDnIRSInfosGetResidualHistory(infos, &history);
    aclsolverDnIRSInfosDestroy(infos);
    return status;
}
```

See [test_host_irs_infos.py](../../tests/common/test_host_irs_infos.py) for the Host regression test.
