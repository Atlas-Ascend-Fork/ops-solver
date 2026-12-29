# DnCungtr_bufferSize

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

Call this query before [aclsolverDnCungtr](cungtr.md) with the same `uplo`, `n` and `lda`.

## Function Description

Returns `max(0, n - 1)`, the number of `aclsolverFloatComplex` elements needed for one Householder vector. Allocate `sizeof(aclsolverFloatComplex) * lwork` bytes on the Device.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnCungtr_bufferSize(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    int n,
    const aclsolverFloatComplex* A,
    int lda,
    const aclsolverFloatComplex* tau,
    int* lwork);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER`, matching Chetrd. |
| `n` | Input | Order of Q, `n >= 0`. |
| `A` | Input | Device matrix address. May be null. |
| `lda` | Input | Column stride in elements, `lda >= max(1, n)`. |
| `tau` | Input | Device reflector coefficients. May be null. |
| `lwork` | Output | Writable Host integer. Unchanged on failure. |

**Operator constraints**

The byte count `sizeof(aclsolverFloatComplex) * lda * n` must fit in `ptrdiff_t`. Use a naturally aligned Host output.

**Invocation implementation**

The query runs synchronously on the Host with an active ACL context. It reads no Device data and requires no bound stream.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The workspace count was written. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid triangle, dimension, address or byte count. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Null handle. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | No active ACL context. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |

## Invocation Example

For order three the query returns two elements, or 16 bytes.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryQ(aclsolverHandle_t handle, int& lwork)
{
    return aclsolverDnCungtr_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, 3, nullptr, 3, nullptr, &lwork);
}
```
