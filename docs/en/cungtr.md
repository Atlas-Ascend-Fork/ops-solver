# DnCungtr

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

Use the packed output of Chetrd for a single-precision Hermitian matrix. Query the workspace with [aclsolverDnCungtr_bufferSize](cungtr_buffer_size.md) before calling this routine.

## Function Description

Overwrites the packed matrix with the full $n \times n$ unitary matrix $Q$. Each reflector is $H_i=I-\tau_i v_i v_i^{H}$. With one-based indices, $\tau_i$ is `tau[i - 1]` for $1 \le i < n$.

| Triangle | Reflector vector | Product |
| --- | --- | --- |
| LOWER | $v_i(i+1)=1$, with entries below it taken from column $i$ of $A$. Earlier entries are zero. | $Q=H_1 H_2 \cdots H_{n-1}$ |
| UPPER | $v_i(i)=1$, with entries above it taken from column $i+1$ of $A$. Later entries are zero. | $Q=H_{n-1} \cdots H_2 H_1$ |

The tridiagonal entries are ignored. A zero coefficient gives the identity regardless of the stored vector.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnCungtr(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    int n,
    aclsolverFloatComplex* A,
    int lda,
    const aclsolverFloatComplex* tau,
    aclsolverFloatComplex* work,
    int lwork,
    int* devInfo);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER`, matching Chetrd. |
| `n` | Input | Order of Q, `n >= 0`. |
| `A` | Input/output | Device matrix of `lda * n` elements in column-major order. The first `n` rows receive Q. Column padding is unchanged. |
| `lda` | Input | Column stride in elements, `lda >= max(1, n)`. |
| `tau` | Input | The `n - 1` Device coefficients from Chetrd for `n > 1`. Preserved. |
| `work` | Scratch | Device workspace of `lwork` elements of type `aclsolverFloatComplex`. |
| `lwork` | Input | Element count, at least `max(0, n - 1)`. |
| `devInfo` | Output | Writable Device integer. |

**Operator constraints**

Use nonoverlapping, naturally aligned buffers on the current Device. The matrix byte count must fit in `ptrdiff_t`. When `n = 1`, the result is `[1]`. When `n = 0`, `A` may be null. For both sizes `tau` and `work` may be null, with `lwork = 0`. Always supply `devInfo`.

**Invocation implementation**

Use `aclsolverSetStream` to bind a non-null stream. Nonempty problems run asynchronously on AI Core. Synchronize that stream before reading results on the Host or releasing buffers. Empty problems and argument errors with a valid destination synchronize the stream before writing `devInfo`.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The call succeeded. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Missing stream, invalid triangle, size, pointer, overlap or insufficient workspace. |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Launch, synchronization or status transfer failed. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Null handle. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | No active ACL context. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |

Check the return value first. On success `devInfo = 0` after synchronization. If an input is invalid, `devInfo = -i` identifies its one-based position excluding `handle`. An invalid handle, unbound stream or unsafe `devInfo` address prevents reporting through `devInfo`.

## Invocation Example

Pass the Device outputs of a lower-triangle reduction of order three, a workspace of two elements and one Device integer. Synchronize the bound stream before inspecting Q.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t FormLowerQ(aclsolverHandle_t handle, aclsolverFloatComplex* a, const aclsolverFloatComplex* tau,
                             aclsolverFloatComplex* work, int* devInfo)
{
    return aclsolverDnCungtr(handle, ACLSOLVER_FILL_MODE_LOWER, 3, a, 3, tau, work, 2, devInfo);
}
```
